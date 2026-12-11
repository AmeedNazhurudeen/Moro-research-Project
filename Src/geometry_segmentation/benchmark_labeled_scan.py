"""Benchmark the saved June 21 predictions against the labelled CloudCompare backup."""

import csv
import json
import re
import struct
from pathlib import Path

import laspy
import networkx as nx
import numpy as np
from cloud_io import read_ply

PROJECT = Path(__file__).resolve().parents[2]


DATASET = "230621pc_kinematic_calibration"
DATA = PROJECT / "Final_code" / "data" / DATASET
OUT = DATA / "output" / "benchmark_without_original_p12"
GT_BIN = DATA / "temp" / "after_removing_12th_plant" / f"{DATASET}-plant_soil(after_intance_labled).bin"
GT_LAS = DATA / f"{DATASET}_GT_manual_plant_instance(full_labe_without_12thplantl).las"
PRED = (
    PROJECT / "plant_instance_segmentation_extratrees" / "review" / DATASET
    / "candidate_axes_all_points.ply"
)
SOIL_PRED = DATA / "output" / "soil_segmentation" / f"{DATASET}_classified_all_nosideband.ply"
BLOCK = 500_000
CC_NAMES = re.compile(
    rb"\x00P(?:\x00[0-9]){2}\x00-(?:\x00m\x00a\x00i\x00n|\x00t\x00[0-9])"
    rb"|\x00s\x00o\x00i\x00l|\x00r\x00e\x00s\x00i\x00d\x00u\x00a\x00l"
    rb"|(?:class_id|plant_id|shoot_id|leaf_id)\x00{8}"
)


def scan_cloud_layout():
    """Find the named clouds and constant fields in this version-40 CC backup."""
    clouds, fields = [], []
    with GT_BIN.open("rb") as stream, GT_BIN.open("rb") as probe:
        if stream.read(8) != b"CCB2" + struct.pack("<I", 40):
            raise ValueError("Unexpected CloudCompare BIN header")
        tail = b""
        while chunk := stream.read(8 * 1024 * 1024):
            offset = stream.tell() - len(chunk) - len(tail)
            buf = tail + chunk
            for match in CC_NAMES.finditer(buf):
                if match.end() <= len(tail):
                    continue
                position = offset + match.start()
                name = match[0]
                if name[0]:
                    fields.append((position, name.rstrip(b"\0").decode()))
                    continue
                probe.seek(position - 4)
                if int.from_bytes(probe.read(4), "big") != len(name):
                    continue
                header = probe.read(1300)
                shift = struct.pack("<dddd", -356743, -5608006, 0, 1)
                start = header.find(shift)
                if start < 0 or header[start + 32:start + 35] != b"\0\0\3":
                    continue
                count = struct.unpack_from("<I", header, start + 35)[0]
                clouds.append((position, name.decode("utf-16-be"), count, position + start + 39))
            tail = buf[-40:]
    return clouds, fields


def gt_clouds(layout=None):
    clouds, fields = scan_cloud_layout() if layout is None else layout
    if not clouds or len({cloud[1] for cloud in clouds}) != len(clouds):
        raise ValueError("Missing or repeated GT clouds")
    for i, (_, name, count, xyz_offset) in enumerate(clouds):
        end = clouds[i + 1][0] if i + 1 < len(clouds) else GT_BIN.stat().st_size
        values = {}
        for offset, field in fields:
            if not xyz_offset + 12 * count <= offset < end:
                continue
            with GT_BIN.open("rb") as stream:
                stream.seek(offset + 256)
                marker = stream.read(5)
            if marker == struct.pack("<BI", 1, count):
                array = np.memmap(GT_BIN, mode="r", dtype="<f4", offset=offset + 261, shape=(count,))
                value = int(array[0])
                if field in values or not np.all(array == value):
                    raise ValueError(f"{name}: invalid constant {field}")
                values[field] = value
        if values.keys() != {"class_id", "plant_id", "shoot_id"}:
            raise ValueError(f"{name}: unexpected fields {values}")
        if name.startswith("P"):
            part = name.split("-")[1]
            expected = (1, int(name[1:3]), 0 if part == "main" else int(part[1:]))
        else:
            expected = (0 if name == "soil" else 2, -1, -1)
        actual = tuple(values[k] for k in ("class_id", "plant_id", "shoot_id"))
        if actual != expected:
            raise ValueError(f"{name}: scalar fields {actual} differ from expected values {expected}")
        yield dict(name=name, count=count, offset=xyz_offset, **values)


def keys(xyz_mm):
    """Pack scan-relative integer XYZ without collisions."""
    if (xyz_mm < 0).any() or (xyz_mm >= (4096, 16384, 2048)).any():
        raise ValueError("Coordinates outside the benchmark grid")
    x, y, z = xyz_mm.astype(np.uint64, copy=False).T
    return (x << 25) | (y << 11) | z


def xyz(rows):
    return np.column_stack([rows[n] for n in ("x", "y", "z")])


def cc_keys(cloud, origin):
    coords = np.memmap(
        GT_BIN, mode="r", dtype="<f4", offset=cloud["offset"], shape=(cloud["count"], 3)
    )
    for start in range(0, len(coords), BLOCK):
        mm = 1000 * coords[start:start + BLOCK].astype(np.float64)
        rounded = np.rint(mm)
        if np.max(np.abs(mm - rounded)) >= 0.13:
            raise ValueError(f"{cloud['name']}: unexpected rounding on the millimetre grid")
        yield keys(rounded.astype(np.int64) - origin)


def locate(sorted_keys, query):
    idx = np.searchsorted(sorted_keys, query)
    hit = (idx < len(sorted_keys)) & (sorted_keys[np.minimum(idx, len(sorted_keys) - 1)] == query)
    return idx, hit


def counts_signature(signature, grid):
    # Compare moments modulo 2**64 so the signature stays fixed-size.
    signature += np.array([len(grid), grid.sum(), np.square(grid).sum()], dtype=np.uint64)


def align_and_score_soil(clouds, work_xyz, origin):
    work_keys, restore = np.unique(keys(np.rint(work_xyz * 1000).astype(np.int64)), return_inverse=True)
    work_hi = np.full((len(work_keys), 3), -2, dtype=np.int16)
    work_lo = np.full_like(work_hi, np.iinfo(np.int16).max)
    full_signature = np.zeros(3, dtype=np.uint64)
    maize_keys = []
    for cloud in sorted(clouds, key=lambda row: row["class_id"] != 1):
        code = (cloud["class_id"], cloud["plant_id"], cloud["shoot_id"])
        if code[0] != 1 and maize_keys is not None:
            maize_grid, maize_counts = np.unique(np.concatenate(maize_keys), return_counts=True)
            maize_keys = None
            conflicts = np.zeros(len(maize_grid), dtype=bool)
        for grid in cc_keys(cloud, origin):
            counts_signature(full_signature, grid)
            index, hit = locate(work_keys, grid)
            np.minimum.at(work_lo, index[hit], code)
            np.maximum.at(work_hi, index[hit], code)
            if code[0] == 1:
                maize_keys.append(grid)
            else:
                index, hit = locate(maize_grid, grid)
                conflicts[index[hit]] = True

    positive = read_ply(SOIL_PRED)
    tp = fp = fn = tn = excluded = 0
    pred_signature = np.zeros(3, dtype=np.uint64)
    safe_maize = ~conflicts
    evaluated_maize = 0
    for start in range(0, len(positive), BLOCK):
        rows = positive[start:start + BLOCK]
        grid = keys(np.rint(xyz(rows) * 1000).astype(np.int64))
        counts_signature(pred_signature, grid)
        index, hit = locate(maize_grid, grid)
        scored = np.ones(len(rows), dtype=bool)
        scored[hit] = safe_maize[index[hit]]
        pred_maize = (rows["red"] == 13) & (rows["green"] == 217) & (rows["blue"] == 26)
        tp += int(np.count_nonzero(scored & hit & pred_maize))
        fp += int(np.count_nonzero(scored & ~hit & pred_maize))
        fn += int(np.count_nonzero(scored & hit & ~pred_maize))
        tn += int(np.count_nonzero(scored & ~hit & ~pred_maize))
        excluded += int(np.count_nonzero(~scored))
        evaluated_maize += int(np.count_nonzero(scored & hit))
    if not np.array_equal(full_signature, pred_signature):
        raise ValueError("Full-scan GT and prediction coordinate signatures differ")
    if evaluated_maize != maize_counts[safe_maize].sum():
        raise ValueError("Full-scan maize coordinate counts differ")

    soil = dict(
        true_positive=tp, false_positive=fp, false_negative=fn, true_negative=tn,
        ambiguous_coordinate_points=excluded, evaluated_points=tp + fp + fn + tn,
        maize_iou=tp / (tp + fp + fn), non_maize_iou=tn / (tn + fp + fn),
        maize_precision=tp / (tp + fp), maize_recall=tp / (tp + fn),
        accuracy=(tp + tn) / (tp + fp + fn + tn),
    )
    return work_lo[restore], work_hi[restore], soil


def score_instances(gt, pred, gt_labels, level, variant):
    gt_labels = np.asarray(gt_labels)
    gt_points, pred_points = gt > 0, pred > 0
    pred_labels, pred_n = np.unique(pred[pred_points], return_counts=True)
    gt_n = np.bincount(np.searchsorted(gt_labels, gt[gt_points]), minlength=len(gt_labels))
    both = gt_points & pred_points
    gt_index = np.searchsorted(gt_labels, gt[both])
    pred_index = np.searchsorted(pred_labels, pred[both])
    n_gt, n_pred = len(gt_labels), len(pred_labels)
    overlap = np.bincount(
        gt_index * n_pred + pred_index, minlength=n_gt * n_pred
    ).reshape(n_gt, n_pred)
    union = gt_n[:, None] + pred_n[None, :] - overlap
    iou = np.divide(overlap, union, out=np.zeros_like(overlap, dtype=float), where=union > 0)
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        (int(i), ("axis", int(j)), float(iou[i, j])) for i, j in zip(*np.nonzero(iou))
    )
    matched = {}
    for left, right in nx.max_weight_matching(graph):
        i, axis = (left, right) if isinstance(left, int) else (right, left)
        matched[i] = axis[1]
    detected = iou >= .50
    detection_graph = nx.Graph()
    detection_graph.add_edges_from(
        (int(i), ("axis", int(j))) for i, j in zip(*np.nonzero(detected))
    )
    tp = len(nx.max_weight_matching(detection_graph, maxcardinality=True))
    rows = []
    for i, label in enumerate(gt_labels):
        j = matched.get(i)
        rows.append(dict(
            variant=variant, level=level, gt_id=int(label),
            gt_points=int(gt_n[i]), matched_axis=int(pred_labels[j]) if j is not None else "",
            matched_iou=float(iou[i, j]) if j is not None else 0.0,
            best_axis_iou=float(iou[i].max()) if n_pred else 0.0,
        ))
    return dict(
        gt_instances=n_gt, predicted_axes=n_pred,
        mean_iou=float(sum(iou[i, j] for i, j in matched.items()) / n_gt),
        correct_plant_point_fraction=float(sum(overlap[i, j] for i, j in matched.items()) / gt_n.sum()),
        assigned_plant_point_fraction=float(np.mean(pred[gt > 0] > 0)),
        false_positive_non_maize_points=int(np.count_nonzero((gt == 0) & (pred > 0))),
        true_positive_instances_at_50=int(tp), precision_at_50=float(tp / n_pred) if n_pred else 0.0,
        recall_at_50=float(tp / n_gt), f1_at_50=float(2 * tp / (n_pred + n_gt)),
    ), rows


def main(layout=None):
    print("Recovering labelled clouds...", flush=True)
    clouds = list(gt_clouds(layout))
    with laspy.open(GT_LAS) as stream:
        header = stream.header
        las_fields = list(header.point_format.extra_dimension_names)
        total = header.point_count
        origin = np.rint((header.mins - header.offsets) * 1000).astype(np.int64)
    if sum(c["count"] for c in clouds) != total:
        raise ValueError("The recovered labelled cloud counts do not span the full original scan")

    candidate = read_ply(PRED)
    positions = xyz(candidate)
    plant_ply = DATA / "output" / "soil_segmentation" / f"{DATASET}_plants_only_nosideband.ply"
    if not np.array_equal(xyz(read_ply(plant_ply)[candidate["input_index"]]), positions):
        raise ValueError("Candidate work points do not agree with the source plant cloud")
    print(f"Recovered {len(clouds)} clouds. Aligning the {total:,} scan points...", flush=True)
    lo, hi, soil = align_and_score_soil(clouds, positions, origin)
    same = lo == hi
    plant_ok = same[:, 0] & same[:, 1]
    shoot_ok = plant_ok & same[:, 2]
    plant_gt = np.where(hi[:, 0] == 1, hi[:, 1], 0)
    # 10 * plant + shoot identifies a shoot unambiguously on this scan.
    shoot_gt = np.where(hi[:, 0] == 1, 10 * hi[:, 1] + hi[:, 2], 0)
    maize = [c for c in clouds if c["class_id"] == 1]
    candidates = candidate["candidate_axis_id"]
    conservative = np.where(candidate["assignment_status"] == 1, candidates, 0)
    comparison = {}
    all_rows = []
    for variant, labels in (("conservative", conservative), ("all_proposals", candidates)):
        comparison[variant] = {}
        for level, gt, mask, ids in (
            ("plant", plant_gt, plant_ok, sorted({c["plant_id"] for c in maize})),
            ("shoot", shoot_gt, shoot_ok, sorted(10 * c["plant_id"] + c["shoot_id"] for c in maize)),
        ):
            stats, rows = score_instances(gt[mask], labels[mask], ids, level, variant)
            comparison[variant][level] = stats
            all_rows.extend(rows)

    report = dict(
        dataset=DATASET, ground_truth_source=str(GT_BIN.relative_to(PROJECT)),
        ground_truth_las=str(GT_LAS.relative_to(PROJECT)),
        las_extra_fields=las_fields, full_scan_points=total,
        manual_classes={str(k): sum(c["count"] for c in clouds if c["class_id"] == k) for k in (0, 1, 2)},
        work_points=len(candidate), matched_xyz=int(np.count_nonzero(hi[:, 0] >= 0)),
        scored_plant_points=int(plant_ok.sum()), scored_shoot_points=int(shoot_ok.sum()),
        scored_maize_plant_points=int(np.count_nonzero(plant_ok & (plant_gt > 0))),
        scored_maize_shoot_points=int(np.count_nonzero(shoot_ok & (shoot_gt > 0))),
        full_scan_maize_mask=soil, instance_metrics=comparison,
        gt_clouds=[{k: v for k, v in c.items() if k != "offset"} for c in clouds],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (OUT / "per_instance_iou.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    np.savez_compressed(
        OUT / "instance_evaluation_points.npz", xyz=positions, input_index=candidate["input_index"],
        gt_class=hi[:, 0], plant_id=plant_gt, shoot_instance_code=shoot_gt,
        plant_score_mask=plant_ok, shoot_score_mask=shoot_ok,
        conservative=conservative, all_proposals=candidates,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "gt_clouds"}, indent=2))


if __name__ == "__main__":
    main()

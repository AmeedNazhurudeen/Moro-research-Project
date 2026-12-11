"""Compare XYZ-only point ownership near contacts in the June 21 maize row."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmark_labeled_scan import DATA, DATASET, OUT, score_instances, xyz
from compare_geometry_only import Geometry, connected, export_cloud, flood, patch_assignment, voxel_index
from cloud_io import read_ply


CONTACT_RADIUS = .018
WIDE_RADIUS = .030
MIN_ABOVE_BASE = .10
RESULTS = OUT / "contact_ownership_comparison"


def contact_evidence(geo):
    a, b = geo.edges.T
    step = (geo.xyz[b] - geo.xyz[a]) / geo.distance[:, None]
    pa, pb = geo.planarity[a], geo.planarity[b]
    na, nb = geo.normals[a], geo.normals[b]
    cross_a = np.abs(np.einsum("ni,ni->n", step, na))
    cross_b = np.abs(np.einsum("ni,ni->n", step, nb))
    alignment = np.abs(np.einsum("ni,ni->n", na, nb))
    # Normals have arbitrary signs. Require evidence at both ends of a proposed cut.
    in_canopy = np.minimum(geo.relative_height[a], geo.relative_height[b]) >= .075
    reliable = (np.minimum(pa, pb) >= .31) & in_canopy
    through_both = reliable & (np.minimum(cross_a, cross_b) >= .48)
    sharp_corner = reliable & (alignment < .58) & (np.maximum(cross_a, cross_b) >= .50)
    tangent = (np.maximum(cross_a, cross_b) <= .51) & (alignment >= .77)
    return through_both, sharp_corner, tangent


def blade_direction_cost(geo):
    a, b = geo.edges.T
    step = (geo.xyz[b] - geo.xyz[a]) / geo.distance[:, None]
    endpoints = (a, b)
    sideways = []
    for idx in endpoints:
        elongated = np.clip((geo.linearity[idx] - .27) / .55, 0, 1)
        above_base = np.clip((geo.relative_height[idx] - .07) / .08, 0, 1)
        alignment = np.abs(np.einsum("ni,ni->n", step, geo.tangents[idx]))
        sideways.append(elongated * above_base * (1 - alignment))
    return geo.surface_cost * (1 + 3 * (sideways[0] + sideways[1]))


def facet_graph(geo, seeds, tangent, risky):
    """Build connected facets and use multiple supporting links between facets."""
    cells = np.floor(geo.xyz / .026).astype(np.int32)
    a, b = geo.edges.T
    inside = np.all(cells[a] == cells[b], axis=1)
    patch = connected(len(geo.xyz), geo.edges[inside & tangent])
    owner = np.zeros(len(geo.xyz), np.int32)
    for label, nodes in enumerate(seeds, start=1):
        owner[nodes] = label
    seed_patches = patch[owner > 0]
    lo = np.full(patch.max() + 1, len(seeds) + 1)
    hi = np.zeros_like(lo)
    np.minimum.at(lo, seed_patches, owner[owner > 0])
    np.maximum.at(hi, seed_patches, owner[owner > 0])
    # Do not coarsen two independently seeded surfaces into one facet.
    split = (hi > lo)[patch]
    patch[split] = patch.max() + 1 + np.arange(np.count_nonzero(split))
    _, patch = np.unique(patch, return_inverse=True)
    pair = np.sort(patch[geo.edges], axis=1)
    across = pair[:, 0] != pair[:, 1]
    edges, group = np.unique(pair[across], axis=0, return_inverse=True)
    size = int(patch.max()) + 1
    count = np.bincount(group)
    mean = np.bincount(group, weights=geo.surface_cost[across]) / count
    adverse = np.bincount(group, weights=risky[across]) / count
    freq = np.bincount(patch)
    centers = np.column_stack([
        np.bincount(patch, weights=geo.xyz[:, d]) / freq for d in range(3)
    ])
    gap = np.linalg.norm(centers[edges[:, 1]] - centers[edges[:, 0]], axis=1)
    weights = (gap + mean) * (1 + 4 * adverse) * (1 + .6 / np.sqrt(count))
    labels = flood(size, edges, weights, [np.unique(patch[n]) for n in seeds])
    return labels[patch]


def ambiguous_routes(geo, weights, seeds, labels):
    """Require a lead over the next plausible stalk when assigning canopy points."""
    size = len(geo.xyz)
    best = np.full(size, np.inf)
    second = np.full(size, np.inf)
    for nodes in seeds:
        if not len(nodes):
            continue
        _, distance = flood(size, geo.edges, weights, [nodes], return_distance=True)
        improved = distance < best
        second = np.where(improved, best, np.minimum(second, distance))
        best = np.minimum(best, distance)
    comparable = np.isfinite(second)
    ambiguous = np.zeros(size, dtype=bool)
    margin = second[comparable] - best[comparable]
    ambiguous[comparable] = margin < np.maximum(.009, .08 * second[comparable])
    return np.where(ambiguous & (geo.relative_height >= .075), 0, labels)


def contact_pairs(points, gt, height):
    """Find nearby distinct labelled plants for scoring."""
    ids = np.unique(gt[gt > 0])
    groups = {label: np.flatnonzero(gt == label) for label in ids}
    trees = {label: cKDTree(points[idx]) for label, idx in groups.items()}
    contacts = np.zeros(len(gt), bool)
    wide = np.zeros(len(gt), bool)
    pairs = {}
    for i, a in enumerate(ids[:-1]):
        index_a = groups[a][height[groups[a]] >= MIN_ABOVE_BASE]
        for b in ids[i + 1:]:
            index_b = groups[b][height[groups[b]] >= MIN_ABOVE_BASE]
            close_a = trees[b].query(points[index_a], distance_upper_bound=WIDE_RADIUS)[0]
            close_b = trees[a].query(points[index_b], distance_upper_bound=WIDE_RADIUS)[0]
            wide[index_a[np.isfinite(close_a)]] = True
            wide[index_b[np.isfinite(close_b)]] = True
            pair = np.r_[index_a[close_a <= CONTACT_RADIUS], index_b[close_b <= CONTACT_RADIUS]]
            if len(pair):
                contacts[pair] = True
                pairs[f"P{a:02d}-P{b:02d}"] = pair
    return contacts, wide, pairs


def ownership_counts(aligned, gt, subset):
    assigned = aligned[subset]
    target = gt[subset]
    correct = int(np.count_nonzero(assigned == target))
    unassigned = int(np.count_nonzero(assigned == 0))
    n = len(assigned)
    return dict(
        points=n, correct=correct, wrong=n - correct - unassigned, unassigned=unassigned,
        correct_fraction=correct / n,
    )


def independent_predictions(points, first, inverse, geo, seeds, kmeans, reference_graph):
    yield "euclidean_kmeans", "Euclidean + local k-means", kmeans
    yield "surface_graph", "Surface-weighted graph", reference_graph
    n = len(geo.xyz)
    crossing, corner, tangent = contact_evidence(geo)
    risky = crossing | corner
    base = geo.surface_cost
    edges = geo.edges
    keep = ~crossing
    yield "cut_crossings", "Remove clear cross-surface links", flood(n, edges[keep], base[keep], seeds)[inverse]
    keep = ~risky
    yield "cut_cross_and_turn", "Remove crossing and sharp-turn links", flood(n, edges[keep], base[keep], seeds)[inverse]
    weighted = base * (1 + 7 * crossing + 4 * corner)
    penalty_labels = flood(n, edges, weighted, seeds)
    yield "soft_contact_penalty", "Penalize likely contact shortcuts", penalty_labels[inverse]
    yield "voxel_patches", "Coarse surface patch graph", patch_assignment(geo, seeds)[inverse]
    yield "connected_facets", "Connected facets with contact evidence", facet_graph(geo, seeds, tangent, risky)[inverse]
    directed_cost = blade_direction_cost(geo)
    yield "blade_direction_graph", "Graph follows local blade direction", flood(n, edges, directed_cost, seeds)[inverse]
    yield "blade_direction_patches", "Surface patches + blade direction", patch_assignment(
        geo, seeds, weights=directed_cost
    )[inverse]
    prior = kmeans[first]
    a, b = edges.T
    across_prior = (prior[a] > 0) & (prior[b] > 0) & (prior[a] != prior[b])
    bridged = base * (1 + 3 * across_prior + 5 * risky)
    yield "guided_surface_graph", "Surface graph guided by coarse plant groups", flood(n, edges, bridged, seeds)[inverse]
    selective = ambiguous_routes(geo, weighted, seeds, penalty_labels)
    yield "soft_with_abstention", "Contact penalty with uncertain routes left open", selective[inverse]

    # Work at the original 4 mm representative resolution with the same exact seed points.
    fine = Geometry(points)
    fine_seeds = [first[nodes] for nodes in seeds]
    cross_fine, turn_fine, _ = contact_evidence(fine)
    labels = flood(len(points), fine.edges, fine.surface_cost, fine_seeds)
    yield "fine_surface_graph", "Finer surface graph (4 mm)", labels
    fine_cost = fine.surface_cost * (1 + 7 * cross_fine + 4 * turn_fine)
    yield "fine_contact_penalty", "Finer graph + contact penalty (4 mm)", flood(
        len(points), fine.edges, fine_cost, fine_seeds
    )


def main():
    with np.load(OUT / "instance_evaluation_points.npz") as reference:
        gt = reference["plant_id"]
        valid = reference["plant_score_mask"]
        source_index = reference["input_index"]
        expected_xyz = reference["xyz"]
    path = DATA / "output" / "soil_segmentation" / f"{DATASET}_plants_only_nosideband.ply"
    positions = xyz(read_ply(path)[source_index])
    if not np.all(valid) or not np.array_equal(positions, expected_xyz):
        raise ValueError("The fixed scan points do not agree with the labelled reference")
    points = positions.astype(float) - positions.min(axis=0)
    first, inverse = voxel_index(points, .008)
    geo = Geometry(points[first])
    basal, _, _, _ = geo.row_seeds()
    seeds = geo.seed_nodes(basal)
    with np.load(OUT / "geometry_only_comparison" / "predictions.npz") as previous:
        if not np.array_equal(positions, previous["xyz"]):
            raise ValueError("Previous predictions were made on different points")
        kmeans, surface = previous["euclidean_kmeans_plant"], previous["surface_geodesic_plant"]
    # Scoring dataset only. The prediction functions never receive a ground-truth label.
    near, wide, pairs = contact_pairs(points, gt, geo.relative_height[inverse])
    pair, focus = max(pairs.items(), key=lambda entry: len(entry[1]))
    print(f"{near.sum():,} points near contacts, {len(pairs)} plant pairs. Focus: {pair}.", flush=True)

    rows, comparisons, predictions = [], [], {}
    ids = np.unique(gt[gt > 0])
    for name, description, pred in independent_predictions(points, first, inverse, geo, seeds, kmeans, surface):
        stats, matches = score_instances(gt, pred, ids, "plant", name)
        mapping = {int(r["matched_axis"]): r["gt_id"] for r in matches if r["matched_axis"]}
        # -1 flags an assigned prediction that could not be matched to any GT plant.
        mapped = np.where(pred > 0, -1, 0)
        for pred_id, gt_id in mapping.items():
            mapped[pred == pred_id] = gt_id
        contact = ownership_counts(mapped, gt, near)
        maize = ownership_counts(mapped, gt, gt > 0)
        comparisons.append(dict(
            method=name, description=description, whole_plant_mean_iou=stats["mean_iou"],
            whole_plants_matched_at_50=stats["true_positive_instances_at_50"],
            near_contact=contact, contact_30mm=ownership_counts(mapped, gt, wide),
            all_maize=maize, focus_pair=ownership_counts(mapped, gt, focus),
        ))
        rows.extend(
            dict(method=name, pair=pair_key, **ownership_counts(mapped, gt, mask)) for pair_key, mask in pairs.items()
        )
        predictions[name] = pred
        predictions[name + "_matched"] = mapped
        print(f"{description}: near-contact {contact['correct_fraction']:.1%}; plant mIoU {stats['mean_iou']:.1%}",
              flush=True)
    comparisons.sort(key=lambda result: result["near_contact"]["correct_fraction"], reverse=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    best = comparisons[0]["method"]
    report = dict(
        dataset=DATASET, level="plant ownership from known plant IDs",
        reference_scope="Individual leaves and stalk/leaf tissue are not labelled in this reference.",
        definition="Reference maize point at least 100 mm above the local low-percentile baseline "
                   "with a different labelled plant point within 18 mm in 3D.",
        contact_points=int(near.sum()), contact_points_30mm=int(wide.sum()), plant_pairs=len(pairs), focus_pair=pair,
        focus_points=len(focus), best_method=best, methods=comparisons,
    )
    (RESULTS / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (RESULTS / "per_pair.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(RESULTS / "contact_predictions.npz", xyz=positions, plant_gt=gt,
                        near_contact=near, contact_30mm=wide, focus_indices=focus, **predictions)
    export_cloud(RESULTS / f"{best}.ply", positions, predictions[best], None)


if __name__ == "__main__":
    main()

"""Compare XYZ-only maize segmentation methods on a fixed set of scan points."""

import argparse
import csv
import json
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from benchmark_labeled_scan import DATA, DATASET, OUT, score_instances, xyz
from cloud_io import instance_colors, read_ply, write_ply


METHODS = {
    "canopy_watershed": "Canopy height watershed",
    "basal_voronoi": "Basal density peaks + Voronoi",
    "basal_dbscan": "Basal DBSCAN + Voronoi",
    "euclidean_components": "Euclidean connected components",
    "euclidean_kmeans": "Euclidean components + local k-means",
    "layer_propagation": "Bottom-up graph propagation",
    "distance_geodesic": "Distance-weighted geodesic",
    "surface_geodesic": "Surface-weighted geodesic",
    "seeded_forest": "Seeded minimum-spanning forest",
    "patch_geodesic": "Surface patch graph",
    "stalk_tracks": "Vertical stalk tracks + geodesic",
    "short_stalk_tracks": "Short and leaning stalk tracks + geodesic",
}


def voxel_index(points, edge):
    cells = np.floor((points - points.min(0)) / edge).astype(np.int32)
    _, first, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    return first, inverse


class Components:
    def __init__(self, size):
        self.parent = list(range(size))
        self.size = [1] * size

    def root(self, a):
        while a != self.parent[a]:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def merge_roots(self, a, b):
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        return a

    def labels(self):
        return np.unique([self.root(i) for i in range(len(self.parent))], return_inverse=True)[1]


def connected(size, endpoints):
    sets = Components(size)
    for i, j in endpoints.tolist():
        a, b = sets.root(i), sets.root(j)
        if a != b:
            sets.merge_roots(a, b)
    return sets.labels()


def dbscan(points, radius, min_samples):
    """Cluster core points and attach nearby border points."""
    tree = cKDTree(points)
    core = tree.query_ball_point(points, radius, return_length=True) >= min_samples
    labels = np.zeros(len(points), dtype=np.int32)
    if core.any():
        core_tree = cKDTree(points[core])
        pairs = core_tree.query_pairs(radius, output_type="ndarray")
        core_labels = connected(core.sum(), pairs) + 1
        distance, owner = core_tree.query(points)
        labels[distance <= radius] = core_labels[owner[distance <= radius]]
    return labels


@dataclass
class Track:
    centers: list
    support: list

    def slope(self):
        recent = np.asarray(self.centers[-5:])
        if len(recent) < 3 or np.ptp(recent[:, 2]) < .02:
            return np.zeros(2)
        return np.polynomial.polynomial.polyfit(recent[:, 2], recent[:, :2], 1)[1]


class Geometry:
    def __init__(self, xyz_points):
        self.xyz = xyz_points
        self.tree = cKDTree(xyz_points)
        _, neighbors = self.tree.query(xyz_points, k=min(19, len(xyz_points)), workers=2)
        self.normals = np.empty_like(xyz_points)
        self.tangents = np.empty_like(xyz_points)
        self.planarity = np.empty(len(xyz_points))
        self.upright = np.empty(len(xyz_points))
        self.linearity = np.empty(len(xyz_points))
        for start in range(0, len(xyz_points), 10_000):
            block = slice(start, start + 10_000)
            samples = xyz_points[neighbors[block]]
            relative = samples - samples.mean(1, keepdims=True)
            values, vectors = np.linalg.eigh(np.einsum("nki,nkj->nij", relative, relative))
            largest = np.maximum(values[:, 2], 1e-10)
            self.normals[block] = vectors[:, :, 0]
            self.tangents[block] = vectors[:, :, 2]
            self.planarity[block] = (values[:, 1] - values[:, 0]) / largest
            self.linearity[block] = (values[:, 2] - values[:, 1]) / largest
            self.upright[block] = np.abs(vectors[:, 2, 2])

        # A local low percentile accommodates slope without requiring a surveyed ground model.
        xy = xyz_points[:, :2]
        along, height = xyz_points[:, 1:].T
        row_bin = np.floor(along / .25).astype(int)
        group = np.unique(row_bin)
        centers = (group + .5) * .25
        bottom, center_x = [], []
        for value in group:
            idx = np.flatnonzero(row_bin == value)
            bottom.append(np.quantile(height[idx], .10))
            center_x.append(np.median(xy[idx, 0]))
        self.ground = np.interp(along, centers, gaussian_filter1d(bottom, 1))
        self.relative_height = height - self.ground
        self.row_center = np.interp(along, centers, gaussian_filter1d(center_x, 1.4))
        self.axis_evidence = (
            (self.upright >= .65) & (self.linearity >= .33)
            & (np.abs(xy[:, 0] - self.row_center) <= .21)
        )
        self.basal = self.axis_evidence & (self.relative_height >= -.035) & (self.relative_height <= .16)
        self.edges, self.distance = self.neighbor_edges(neighbors)
        self.surface_cost = self.surface_weights(self.edges, self.distance)

    def neighbor_edges(self, neighbors):
        source = np.repeat(np.arange(len(neighbors)), neighbors.shape[1] - 1)
        target = neighbors[:, 1:].ravel()
        distance = np.linalg.norm(self.xyz[target] - self.xyz[source], axis=1)
        keep = (distance > 0) & (distance <= .027)
        edges = np.sort(np.column_stack((source[keep], target[keep])), axis=1)
        edges, idx = np.unique(edges, axis=0, return_index=True)
        return edges.astype(np.int32), distance[keep][idx]

    def surface_weights(self, edges, distance):
        a, b = edges.T
        delta = (self.xyz[b] - self.xyz[a]) / distance[:, None]
        pa, pb = self.planarity[a], self.planarity[b]
        na, nb = self.normals[a], self.normals[b]
        cross = .5 * (pa * np.abs(np.sum(delta * na, axis=1)) + pb * np.abs(np.sum(delta * nb, axis=1)))
        tilt = np.minimum(pa, pb) * (1 - np.abs(np.sum(na * nb, axis=1)))
        return distance * (1 + 4 * cross + 2 * tilt)

    def row_seeds(self, canopy=False):
        along = self.xyz[:, 1]
        cell = .018
        frequency = int(np.ceil(along.max() / cell)) + 1
        cells = (along / cell).astype(int)
        if canopy:
            profile = np.zeros(frequency)
            np.maximum.at(profile, cells, self.relative_height)
        else:
            profile = np.bincount(cells[self.basal], minlength=frequency).astype(float)
        profile = gaussian_filter1d(profile, 1.7)
        peaks = np.flatnonzero(
            (profile[1:-1] >= profile[:-2]) & (profile[1:-1] > profile[2:])
        ) + 1
        selected = []
        for peak in sorted(peaks, key=lambda p: profile[p], reverse=True):
            if profile[peak] < max(.16 if canopy else 1.5, profile.max() * .11):
                break
            if all(abs(peak - previous) * cell >= .27 for previous in selected):
                selected.append(peak)
        selected.sort()
        centers = []
        for peak in selected:
            near = np.abs(along - (peak + .5) * cell) <= .11
            choose = near & self.basal
            if not choose.any():
                choose = near
            centers.append(np.median(self.xyz[choose, :2], axis=0))
        return np.asarray(centers).reshape(-1, 2), profile, selected, cells

    def dbscan_seeds(self):
        low_xy = self.xyz[self.basal & (self.relative_height <= .11), :2]
        labels = dbscan(low_xy, .045, 10)
        centers = []
        for label in np.unique(labels[labels > 0]):
            cluster = low_xy[labels == label]
            if len(cluster) >= 20:
                centers.append(np.median(cluster, axis=0))
        return np.array(sorted(centers, key=lambda p: p[1])).reshape(-1, 2)

    def seed_nodes(self, centers):
        if not len(centers):
            return []
        xy_distance, nearest = cKDTree(centers).query(self.xyz[:, :2])
        seeds = []
        for label, center in enumerate(centers):
            candidate = np.flatnonzero(
                (nearest == label) & (xy_distance <= .055)
                & (self.relative_height >= -.025) & (self.relative_height <= .14)
            )
            if not len(candidate):
                candidate = np.flatnonzero((nearest == label) & (xy_distance <= .09))
            evidence = candidate[self.axis_evidence[candidate]]
            if len(evidence) >= 4:
                candidate = evidence
            # Use basal support so upper leaf tips cannot become starting points.
            if len(candidate):
                top = np.quantile(self.xyz[candidate, 2], .40) + .022
                candidate = candidate[self.xyz[candidate, 2] <= top]
            seeds.append(candidate)
        return seeds


def nearest_center(points, centers):
    return cKDTree(centers).query(points)[1] + 1 if len(centers) else np.zeros(len(points), np.int32)


def widest_basin(profile, peaks, cells):
    if not peaks:
        return np.zeros(len(cells), np.int32)
    cuts = [a + np.argmin(profile[a:b + 1]) for a, b in zip(peaks, peaks[1:])]
    return np.searchsorted(cuts, cells, side="left") + 1


def component_partition(geo, centers=None):
    links = geo.edges[geo.distance <= .018]
    components = connected(len(geo.xyz), links)
    labels = np.zeros(len(geo.xyz), np.int32)
    next_id = 1
    for component in np.flatnonzero(np.bincount(components) >= 65):
        idx = np.flatnonzero(components == component)
        points = geo.xyz[idx]
        if np.ptp(points[:, 2]) < .075:
            continue
        if centers is None:
            labels[idx] = next_id
            next_id += 1
            continue
        xy = points[:, :2]
        seed_distance, seed_id = cKDTree(xy).query(centers)
        active = np.flatnonzero((seed_distance < .10) & (geo.relative_height[idx[seed_id]] < .20))
        if not len(active):
            distance, owner = cKDTree(centers).query(np.median(xy, axis=0))
            if distance < .40:
                labels[idx] = owner + 1
            continue
        initial = centers[active]
        centroids = initial.copy()
        for _ in range(8):
            assigned = nearest_center(xy, centroids) - 1
            for j in range(len(centroids)):
                members = xy[assigned == j]
                if len(members):
                    update = members.mean(axis=0)
                    step = update - initial[j]
                    centroids[j] = initial[j] + step * min(1.0, .15 / max(np.linalg.norm(step), 1e-8))
        labels[idx] = active[nearest_center(xy, centroids) - 1] + 1
    return labels


def flood(size, edges, weights, seeds, height=None, return_distance=False):
    """Multi-source shortest paths, optionally allowing only small downward steps."""
    a, b = edges.T
    source, target = np.r_[a, b], np.r_[b, a]
    cost = np.tile(weights, 2)
    if height is not None:
        keep = (height[target] - height[source]) >= -.010
        source, target, cost = source[keep], target[keep], cost[keep]
    order = np.argsort(source, kind="stable")
    target, cost = target[order].tolist(), cost[order].tolist()
    bounds = np.r_[0, np.cumsum(np.bincount(source, minlength=size))].tolist()
    distance = [float("inf")] * size
    owner = [0] * size
    queue = []
    for j, nodes in enumerate(seeds, start=1):
        for i in nodes.tolist():
            if distance[i] != 0:
                distance[i], owner[i] = 0., j
                heappush(queue, (0., i))
    while queue:
        current, i = heappop(queue)
        if current > distance[i]:
            continue
        for edge in range(bounds[i], bounds[i + 1]):
            j = target[edge]
            proposed = current + cost[edge]
            if proposed < distance[j]:
                distance[j], owner[j] = proposed, owner[i]
                heappush(queue, (proposed, j))
    labels = np.asarray(owner, np.int32)
    return (labels, np.asarray(distance)) if return_distance else labels


def spanning_forest(size, edges, weights, seeds):
    sets = Components(size)
    owner = [0] * size
    for i, group in enumerate(seeds, start=1):
        for node in group.tolist():
            owner[node] = i
    for a, b in edges[np.argsort(weights, kind="stable")].tolist():
        a, b = sets.root(a), sets.root(b)
        if a != b and (not owner[a] or not owner[b] or owner[a] == owner[b]):
            label = owner[a] or owner[b]
            owner[sets.merge_roots(a, b)] = label
    return np.asarray([owner[sets.root(i)] for i in range(size)], np.int32)


def patch_assignment(geo, seeds, weights=None):
    cells = np.floor(geo.xyz / .022).astype(np.int32)
    direction = np.argmax(np.abs(geo.normals), axis=1)
    direction[geo.planarity < .25] = 3
    _, inverse = np.unique(np.column_stack((cells, direction)), axis=0, return_inverse=True)
    pair = np.sort(inverse[geo.edges], axis=1)
    across = pair[:, 0] != pair[:, 1]
    edges, group = np.unique(pair[across], axis=0, return_inverse=True)
    cost = np.full(len(edges), np.inf)
    edge_weights = geo.surface_cost if weights is None else weights
    np.minimum.at(cost, group, edge_weights[across])
    groups = [np.unique(inverse[nodes]) for nodes in seeds]
    return flood(int(inverse.max()) + 1, edges, cost, groups)[inverse]


def stalk_tracks(geo, allow_short):
    if allow_short:
        eligible = (geo.upright >= .53) & (geo.linearity >= .27)
        min_span, max_gap, max_fit = .071, .055, .019
    else:
        eligible = geo.axis_evidence.copy()
        min_span, max_gap, max_fit = .115, .063, .017
    eligible &= (
        (geo.relative_height >= -.035) & (geo.relative_height <= .39)
        & (np.abs(geo.xyz[:, 0] - geo.row_center) <= .23)
    )
    index = np.flatnonzero(eligible)
    bars = (geo.xyz[index, 2] / .016).astype(int)
    tracks = []
    for layer in np.unique(bars):
        ids = index[bars == layer]
        if len(ids) < 3:
            continue
        points = geo.xyz[ids]
        pairs = cKDTree(points[:, :2]).query_pairs(.014, output_type="ndarray")
        groups = connected(len(ids), pairs)
        members = [ids[groups == g] for g in np.flatnonzero(np.bincount(groups) >= 3)]
        if not members:
            continue
        centers = np.array([np.median(geo.xyz[group], axis=0) for group in members])
        proposals = []
        for j, track in enumerate(tracks):
            last = track.centers[-1]
            dz = centers[:, 2] - last[2]
            if np.min(dz) > max_gap:
                continue
            slope = np.clip(track.slope(), -.9, .9)
            error = np.linalg.norm(centers[:, :2] - last[:2] - dz[:, None] * slope, axis=1)
            gate = (dz > 0) & (dz <= max_gap) & (error <= .016 + .35 * dz)
            proposals.extend((error[k], j, k) for k in np.flatnonzero(gate))
        used_tracks, used_centers = set(), set()
        for _, j, k in sorted(proposals):
            if j not in used_tracks and k not in used_centers:
                tracks[j].centers.append(centers[k])
                tracks[j].support.append(members[k])
                used_tracks.add(j)
                used_centers.add(k)
        tracks.extend(Track([center], [group]) for k, (center, group) in
                      enumerate(zip(centers, members)) if k not in used_centers)

    accepted = []
    for track in tracks:
        centers = np.asarray(track.centers)
        span = np.ptp(centers[:, 2])
        support = np.concatenate(track.support)
        low = centers[0]
        if (len(centers) < (5 if allow_short else 6) or span < min_span
                or geo.relative_height[track.support[0]].mean() > .135 or len(support) < 17):
            continue
        slope = (centers[-1, :2] - low[:2]) / span
        residual = centers[:, :2] - low[:2] - (centers[:, 2:] - low[2]) * slope
        if np.sqrt(np.mean(np.sum(residual ** 2, axis=1))) > max_fit:
            continue
        # Bring the observed axis towards the local base to compare leaning shoots.
        lower = np.clip(geo.relative_height[track.support[0]].mean() - .02, 0., .080)
        base = low[:2] - lower * np.clip(slope, -.8, .8)
        accepted.append((float(span), base, support))
    kept = []
    for item in sorted(accepted, key=lambda item: -item[0]):
        if all(np.linalg.norm(item[1] - other[1]) >= .021 for other in kept):
            kept.append(item)
    return sorted(kept, key=lambda item: item[1][1])


def group_stalks(tracks):
    """Group axes near the same extrapolated base, without a supplied plant count."""
    groups = []
    membership = np.zeros(len(tracks) + 1, np.int32)
    for i, (_, center, _) in enumerate(tracks, start=1):
        for group_id, bases in enumerate(groups, start=1):
            if all(np.linalg.norm(center - base) <= .12 for base in bases):
                bases.append(center)
                membership[i] = group_id
                break
        else:
            groups.append([center])
            membership[i] = len(groups)
    return membership


def predict(points, methods):
    points = np.asarray(points, dtype=np.float64)
    points = points - points.min(axis=0)
    first, inverse = voxel_index(points, .008)
    if len(first) < 4:
        raise ValueError("At least four occupied voxels are required")
    geo = Geometry(points[first])
    basal, _, _, _ = geo.row_seeds()
    seeds = geo.seed_nodes(basal)
    for key in methods:
        start = perf_counter()
        shoot = None
        if key == "canopy_watershed":
            _, profile, peaks, cells = geo.row_seeds(canopy=True)
            plant = widest_basin(profile, peaks, cells)
        elif key == "basal_voronoi":
            plant = nearest_center(geo.xyz[:, :2], basal)
        elif key == "basal_dbscan":
            plant = nearest_center(geo.xyz[:, :2], geo.dbscan_seeds())
        elif key == "euclidean_components":
            plant = component_partition(geo)
        elif key == "euclidean_kmeans":
            plant = component_partition(geo, basal) if len(basal) else np.zeros(len(geo.xyz), np.int32)
        elif key == "layer_propagation":
            plant = flood(len(geo.xyz), geo.edges, geo.distance, seeds, height=geo.xyz[:, 2])
        elif key == "distance_geodesic":
            plant = flood(len(geo.xyz), geo.edges, geo.distance, seeds)
        elif key == "surface_geodesic":
            plant = flood(len(geo.xyz), geo.edges, geo.surface_cost, seeds)
        elif key == "seeded_forest":
            plant = spanning_forest(len(geo.xyz), geo.edges, geo.surface_cost, seeds)
        elif key == "patch_geodesic":
            plant = patch_assignment(geo, seeds)
        else:
            tracks = stalk_tracks(geo, allow_short=key == "short_stalk_tracks")
            shoot = flood(len(geo.xyz), geo.edges, geo.surface_cost, [t[2] for t in tracks])
            plant = group_stalks(tracks)[shoot]
        elapsed = perf_counter() - start
        yield key, plant[inverse], shoot[inverse] if shoot is not None else None, elapsed


def export_cloud(path, points, plant, shoot):
    fields = {"plant_id": plant}
    if shoot is not None:
        fields["shoot_id"] = shoot
    write_ply(path, points, instance_colors(shoot if shoot is not None else plant), fields)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Plants-only PLY for a different scan")
    parser.add_argument("--output", type=Path, help="Output directory")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--export-ply", action="store_true", help="Export each result for CloudCompare")
    args = parser.parse_args()
    if args.input and not args.output:
        parser.error("--input requires --output")
    out = args.output or OUT / "geometry_only_comparison"
    out.mkdir(parents=True, exist_ok=True)
    if args.input:
        pts = xyz(read_ply(args.input))
        reference = None
    else:
        reference = np.load(OUT / "instance_evaluation_points.npz")
        input_path = DATA / "output" / "soil_segmentation" / f"{DATASET}_plants_only_nosideband.ply"
        pts = xyz(read_ply(input_path)[reference["input_index"]])
        if not np.array_equal(pts, reference["xyz"]):
            raise ValueError("June 21 point order does not match the fixed benchmark")
    results, details = [], []
    predictions = {"xyz": pts}
    for key, plant, shoot, elapsed in predict(pts, args.methods):
        print(f"{METHODS[key]}: {elapsed:.2f} s", flush=True)
        predictions[f"{key}_plant"] = plant
        if shoot is not None:
            predictions[f"{key}_shoot"] = shoot
        if args.export_ply:
            export_cloud(out / f"{key}.ply", pts, plant, shoot)
        if reference is None:
            continue
        summary = dict(method=key, description=METHODS[key], seconds=round(elapsed, 2))
        for level, pred, name in (
            ("plant", plant, "plant_id"),
            ("shoot", shoot, "shoot_instance_code"),
        ):
            if pred is None:
                continue
            mask = reference[f"{level}_score_mask"]
            gt = reference[name][mask]
            ids = np.unique(gt[gt > 0])
            score, rows = score_instances(gt, pred[mask], ids, level, key)
            summary[level] = score
            if level == "shoot":
                summary["main_matched_at_50"] = sum(
                    r["gt_id"] % 10 == 0 and r["matched_iou"] >= .50 for r in rows
                )
                summary["tillers_matched_at_50"] = sum(
                    r["gt_id"] % 10 != 0 and r["matched_iou"] >= .50 for r in rows
                )
            details.extend(rows)
        results.append(summary)
    np.savez_compressed(out / "predictions.npz", **predictions)
    if reference is not None:
        results.sort(key=lambda result: result["plant"]["mean_iou"], reverse=True)
        (out / "summary.json").write_text(json.dumps({
            "dataset": DATASET, "evaluated_points": len(pts),
            "input": "XYZ from the fixed June 21 plants-only working cloud",
            "role_of_ground_truth": "Scoring only. June 21 is the method-selection scan.",
            "plant_count_supplied": False,
            "evaluation": "One-to-one maximum IoU matching. Missing reference instances score zero.",
            "methods": results,
        }, indent=2) + "\n", encoding="utf-8")
        with (out / "leaderboard.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "method", "plant_mean_iou", "plant_groups", "plants_matched_at_50", "plant_f1_at_50",
                "shoot_mean_iou", "shoot_groups", "shoots_matched_at_50", "shoot_f1_at_50",
            ])
            for entry in results:
                plant = entry["plant"]
                shoot = entry.get("shoot", {})
                writer.writerow([
                    entry["description"], plant["mean_iou"], plant["predicted_axes"],
                    plant["true_positive_instances_at_50"], plant["f1_at_50"],
                    shoot.get("mean_iou"), shoot.get("predicted_axes"),
                    shoot.get("true_positive_instances_at_50"), shoot.get("f1_at_50"),
                ])
        with (out / "per_instance_iou.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=details[0].keys())
            writer.writeheader()
            writer.writerows(details)
        for result in results:
            plant = result["plant"]
            shoot = result.get("shoot", {}).get("mean_iou")
            print(f"{result['method']:<24} plants {plant['mean_iou']:.1%} ({plant['predicted_axes']} groups), "
                  f"shoots {shoot if shoot is None else format(shoot, '.1%')}")


if __name__ == "__main__":
    run()

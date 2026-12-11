"""Compare XYZ-only plant partitions and within-plant shoot segmentation on June 21."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh, ArpackNoConvergence
from scipy.cluster.hierarchy import linkage, fcluster

from benchmark_labeled_scan import DATA, DATASET, OUT, score_instances, xyz
from cloud_io import instance_colors, read_ply, write_ply
from compare_contact_ownership import blade_direction_cost
from compare_geometry_only import Geometry, component_partition, connected, flood, stalk_tracks, voxel_index


def groups(labels):
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def plant_partitions(g, centers, cost):
    n = len(g.xyz)
    original = component_partition(g, centers)
    graph = flood(n, g.edges, cost, g.seed_nodes(centers))
    yield "component_kmeans", original
    yield "blade_graph", graph
    for radius in (.014, .022):
        labels = graph.copy()
        parts = groups(connected(n, g.edges[g.distance <= radius]))
        for idx in parts:
            ids, counts = np.unique(original[idx], return_counts=True)
            mode = ids[np.argmax(counts)]
            if not np.any(graph[idx]):
                labels[idx] = mode
            elif mode and np.max(counts) >= .98 * len(idx):
                labels[idx] = mode
        yield f"component_vote_{int(radius*1000)}mm", labels
        # A compact, low, upright component well away from every known base
        # may be a small plant that contributed too few basal density votes.
        extra = labels.copy()
        next_id = len(centers) + 1
        for idx in parts:
            if len(idx) < 30:
                continue
            pts = g.xyz[idx]
            sx, sy, sz = np.ptp(pts, axis=0)
            mid = np.median(pts, axis=0)
            if (.037 <= sz <= .16 and max(sx, sy) < 1.2*sz
                    and abs(mid[0] - np.median(g.row_center[idx])) < .09
                    and np.min(np.linalg.norm(centers - mid[:2], axis=1)) > .115
                    and np.quantile(g.relative_height[idx], .15) < .035
                    and np.mean(g.upright[idx] > .55) > .25):
                extra[idx] = next_id
                next_id += 1
        yield f"component_vote_{int(radius*1000)}mm_small_plants", extra
        # Trace the planted row through the detected bases. Sloping or leaning
        # foliage can shift the median X of an entire canopy away from that row.
        recovered = labels.copy()
        next_id = len(centers) + 1
        for idx in parts:
            if len(idx) < 25:
                continue
            pts = g.xyz[idx]
            sx, sy, sz = np.ptp(pts, axis=0)
            mid = np.median(pts, axis=0)
            row_x = np.interp(mid[1], centers[:,1], centers[:,0])
            if (.035 < sz < .18 and max(sx,sy) < sz and abs(mid[0]-row_x) <= .075
                    and np.min(np.linalg.norm(centers-mid[:2],axis=1)) > .10
                    and np.quantile(g.relative_height[idx],.15) <= .035
                    and np.mean(g.upright[idx] > .55) >= .50):
                recovered[idx] = next_id
                next_id += 1
        yield f"component_vote_{int(radius*1000)}mm_row_recovery", recovered
        if next_id > len(centers)+1:
            # Compete with ordinary bases in 3D only near a newly found short shoot.
            strong = np.concatenate(g.seed_nodes(centers))
            strong_dist = cKDTree(g.xyz[strong]).query(g.xyz)[0]
            weak = np.flatnonzero(recovered > len(centers))
            d, near = cKDTree(g.xyz[weak]).query(g.xyz)
            extension = recovered.copy()
            local = (d < .10) & (d*1.6 < strong_dist) & (g.relative_height < .095)
            extension[local] = recovered[weak[near[local]]]
            yield f"component_vote_{int(radius*1000)}mm_local_competition", extension


def slice_centers(g, idx, origin, center):
    """Centres and member points for compact groups in 16 mm horizontal bands."""
    heights = g.xyz[idx, 2] - origin
    dist = np.linalg.norm(g.xyz[idx, :2] - center, axis=1)
    basal = idx[(heights >= -.03) & (heights <= .29) & (dist <= .24)]
    bands = np.floor((g.xyz[basal, 2] - origin) / .016).astype(int)
    nodes, clouds, layers = [], [], []
    for layer in np.unique(bands):
        subset = basal[bands == layer]
        pairs = cKDTree(g.xyz[subset, :2]).query_pairs(.014, output_type="ndarray")
        for local in groups(connected(len(subset), pairs)):
            if len(local) < 2:
                continue
            ids = subset[local]
            pts = g.xyz[ids]
            pos = np.median(pts, axis=0)
            if np.quantile(np.linalg.norm(pts[:, :2] - pos[:2], axis=1), .85) > .034:
                continue
            nodes.append(pos)
            clouds.append(ids)
            layers.append(layer)
    return np.asarray(nodes).reshape(-1, 3), clouds, np.asarray(layers)


def line_seeds(g, idx, center, span, separation):
    """Vote for a line using support from distinct height layers, then suppress duplicates."""
    origin = np.quantile(g.xyz[idx, 2], .035)
    pts, clouds, bands = slice_centers(g, idx, origin, center)
    if not len(pts):
        return []
    z = pts[:, 2] - origin
    radial = np.linalg.norm(pts[:, :2] - center, axis=1)
    proposals = []
    for i in np.flatnonzero((z < .095) & (radial < .155)):
        dz = z - z[i]
        ends = np.flatnonzero((dz >= span*.75) & (dz <= .175)
                              & (np.linalg.norm(pts[:, :2]-pts[i, :2], axis=1) < 1.35*dz))
        for end in ends:
            slope = (pts[end, :2] - pts[i, :2]) / dz[end]
            residual = np.linalg.norm(pts[:, :2] - pts[i, :2] - dz[:, None]*slope, axis=1)
            near = np.flatnonzero(residual < .019)
            # One representative per layer. End a track at a gap of more than two missed layers.
            rank = near[np.argsort(residual[near], kind="stable")]
            _, best = np.unique(bands[rank], return_index=True)
            track = rank[best]
            for run in np.split(track, np.flatnonzero(np.diff(bands[track]) > 3) + 1):
                if i not in run or end not in run or np.ptp(z[run]) < span:
                    continue
                base = pts[i, :2] + (.05-z[i])*slope
                quality = len(run) * (1 - 8*np.mean(residual[run])) / (1 + .26*np.linalg.norm(slope))
                proposals.append((quality, base, slope, run))
    accepted = []
    for quality, base, slope, run in sorted(proposals, key=lambda x: -x[0]):
        if any(len(np.intersect1d(run, prev)) >= .35*len(run)
               or (np.linalg.norm(base-b) < separation
                   and np.linalg.norm(base+.085*slope-b-.085*s) < separation*1.35)
               for b, s, prev in accepted):
            continue
        accepted.append((base, slope, run))
    return [np.concatenate([clouds[i] for i in run]) for _, _, run in accepted]


def crown_seeds(g, idx, frac, radius=.018, min_share=.017):
    """Use connected crowns above a low cut as markers for shoots with distinct foliage."""
    z = g.xyz[idx, 2]
    low, high = np.quantile(z, [.03, .97])
    ids = idx[z >= low + frac*(high-low)]
    if len(ids) < 10:
        return []
    coords = g.xyz[ids]
    parts = connected(len(ids), cKDTree(coords).query_pairs(radius, output_type="ndarray"))
    seeds = []
    for nodes in groups(parts):
        zz = coords[nodes, 2]
        if len(nodes) >= max(18, min_share*len(idx)) and zz.min() < coords[:,2].min()+.028 and np.ptp(zz) > .04:
            seeds.append(ids[nodes])
    return seeds


def persistent_crowns(g, idx, radius):
    """Split a low crown when two substantial upper branches keep separate basal centres."""
    roots = crown_seeds(g, idx, .04, radius)
    if not roots:
        roots = [idx]
    for frac in (.12,.21,.30):
        branches = crown_seeds(g, idx, frac, radius)
        updated = []
        for root in roots:
            children = [b for b in branches if np.isin(b,root).mean() > .85 and len(b) >= .045*len(root)]
            centers = []
            for b in children:
                pts = g.xyz[b]
                centers.append(np.median(pts[pts[:,2] <= pts[:,2].min()+.025,:2],axis=0))
            if len(children) > 1 and cKDTree(centers).query(centers,k=2)[0][:,1].min() >= .03:
                updated.extend(children)
            else:
                updated.append(root)
        roots = updated
    return roots


def local_crowns(g, idx, center, radius, frac):
    """Find crowns relative to each connected shoot fragment's local bottom."""
    coords = g.xyz[idx]
    parts = connected(len(idx), cKDTree(coords).query_pairs(.018, output_type="ndarray"))
    seeds = []
    low, high = np.quantile(coords[:,2],[.035,.97])
    for members in groups(parts):
        pts = coords[members]
        if len(pts) < max(14,.008*len(idx)) or np.ptp(pts[:,2]) < .033:
            continue
        bottom = np.quantile(pts[:,2],.06)
        anchor = np.median(pts[pts[:,2] <= bottom+.022,:2],axis=0)
        if bottom > low+.32*(high-low)+.025 or np.linalg.norm(anchor-center)>.21:
            continue
        nodes = idx[members]
        crowns = crown_seeds(g,nodes,frac,radius,.022)
        seeds.extend(crowns or [nodes])
    return seeds


def spectral_branches(g, idx, center):
    """Partition a coarse 3D graph at weak links if both sides have basal support."""
    coords = g.xyz[idx]
    reps, inv = voxel_index(coords,.020)
    size = np.bincount(inv)
    means = np.column_stack([np.bincount(inv,weights=col)/size for col in coords.T])
    n = len(reps)
    if n < 20:
        return {t:[idx] for t in (.035,.07,.12)}
    dist, nb = cKDTree(means).query(means,k=min(9,n))
    a = np.repeat(np.arange(n),nb.shape[1]-1)
    b = nb[:,1:].ravel()
    d = dist[:,1:].ravel()
    weights = np.exp(-np.minimum((d/.025)**2,23))*np.sqrt(size[a]*size[b])
    adjacency = csr_matrix((weights,(a,b)),shape=(n,n))
    adjacency = adjacency.maximum(adjacency.T)
    low, high = np.quantile(coords[:,2],[.035,.97])
    cache = {}
    def split(nodes):
        key = tuple(nodes)
        if key in cache:
            return cache[key]
        cache[key] = (1,None,None)
        if len(nodes) < 14:
            return cache[key]
        adj = adjacency[nodes][:,nodes]
        degree = np.asarray(adj.sum(axis=1)).ravel()
        inv_sqrt = 1/np.sqrt(np.maximum(degree,1.e-12))
        symmetric = adj.multiply(inv_sqrt[:,None]).multiply(inv_sqrt).tocsr()
        try:
            vals, vec = eigsh(symmetric,k=min(4,len(nodes)-2),which="LA",v0=np.linspace(.1,1,len(nodes)),
                              tol=1e-5,maxiter=700)
        except ArpackNoConvergence:
            return cache[key]
        for col in np.argsort(vals)[-2::-1]:
            order = np.argsort(vec[:,col]*inv_sqrt,kind="stable")
            pos = np.argsort(order)
            coo = adj.tocoo()
            keep = pos[coo.row] < pos[coo.col]
            start,end,w = pos[coo.row[keep]],pos[coo.col[keep]],coo.data[keep]
            cut = np.cumsum(np.bincount(start,weights=w,minlength=len(nodes))-
                            np.bincount(end,weights=w,minlength=len(nodes)))[:-1]
            volume = np.cumsum(degree[order])[:-1]
            cost = np.maximum(0,cut)*(1/np.maximum(volume,1e-12)+1/np.maximum(degree.sum()-volume,1e-12))
            count = np.cumsum(size[nodes[order]])[:-1]
            valid = np.minimum(count,count[-1]+size[nodes[order[-1]]]-count) >= max(22,.018*len(idx))
            cost[~valid] = np.inf
            for k in np.argsort(cost)[:18]:
                if cost[k] >= min(.12,cache[key][0]):
                    break
                sides = nodes[order[:k+1]],nodes[order[k+1:]]
                bases = []
                for side in sides:
                    pts = means[side]
                    bottom = np.quantile(pts[:,2],.1)
                    if bottom > low+.32*(high-low)+.012 or np.ptp(pts[:,2]) < .043:
                        break
                    base = np.median(pts[pts[:,2] <= bottom+.02,:2],axis=0)
                    if np.linalg.norm(base-center) > .20:
                        break
                    bases.append(base)
                if len(bases)==2 and np.linalg.norm(bases[0]-bases[1])>.030:
                    cache[key] = (cost[k],*sides)
                    break
        return cache[key]
    def visit(nodes,threshold):
        value,left,right = split(nodes)
        if value < threshold:
            return visit(left,threshold)+visit(right,threshold)
        return [idx[np.isin(inv,nodes)]]
    return {t:visit(np.arange(n),t) for t in (.035,.07,.12)}


def segment_shoots(g, plant, axes, weights):
    """Keep routes inside predicted parent plants. Label the largest supported shoot as main."""
    a, b = g.edges.T
    inside = (plant[a] > 0) & (plant[a] == plant[b])
    seeds = []
    for idx, markers in axes:
        if not markers:
            markers = [idx[g.xyz[idx,2] <= np.quantile(g.xyz[idx,2], .15)]]
        seeds.extend(markers)
    labels = flood(len(plant), g.edges[inside], weights[inside], seeds)
    roles = np.full(len(plant), -1, np.int32)
    for idx, _ in axes:
        marked = labels[idx] > 0
        if not np.all(marked):
            ids = idx[marked]
            _, nn = cKDTree(g.xyz[ids]).query(g.xyz[idx[~marked]])
            labels[idx[~marked]] = labels[ids[nn]]
        ids, counts = np.unique(labels[idx], return_counts=True)
        ranks = np.argsort(-counts, kind="stable")
        for rank, j in enumerate(ranks):
            roles[idx[labels[idx] == ids[j]]] = rank
    return labels, roles


def shoot_markers(g, plant, centers, selected=None):
    partitions = [idx for idx in groups(plant) if plant[idx[0]] > 0]
    tracks = stalk_tracks(g, True)
    variants = {}
    def want(key):
        return selected is None or key in selected
    for idx in partitions:
        parent = int(plant[idx[0]])
        center = centers[parent-1] if parent <= len(centers) else np.median(g.xyz[idx,:2], axis=0)
        local_tracks = [support[plant[support] == parent] for _, _, support in tracks
                        if np.mean(plant[support] == parent) > .55]
        if want("adaptive_tracks"):
            variants.setdefault("adaptive_tracks", []).append((idx, local_tracks))
        for frac in (.18, .32):
            key = f"crown_cut_{frac:.2f}"
            if want(key):
                variants.setdefault(key, []).append((idx, crown_seeds(g, idx, frac)))
        for radius in (.012,.016,.022):
            for frac in (.06,.12,.20):
                key = f"crown_{int(radius*1000)}mm_cut_{frac:.2f}"
                if want(key):
                    variants.setdefault(key, []).append((idx, crown_seeds(g,idx,frac,radius)))
            key = f"persistent_crowns_{int(radius*1000)}mm"
            if want(key):
                variants.setdefault(key, []).append((idx, persistent_crowns(g,idx,radius)))
        for radius in (.010,.013,.017):
            for frac in (.12,.24):
                key = f"fragment_crowns_{int(radius*1000)}mm_{frac:.2f}"
                if want(key):
                    variants.setdefault(key, []).append((idx,local_crowns(g,idx,center,radius,frac)))
        if selected is None or any(k.startswith("spectral_") for k in selected):
            for t, markers in spectral_branches(g,idx,center).items():
                if want(f"spectral_basal_{t:.3f}"):
                    variants.setdefault(f"spectral_basal_{t:.3f}",[]).append((idx,markers))
        for span, separation in ((.065,.024),(.085,.028),(.105,.030),(.085,.040)):
            name = f"line_vote_{int(span*1000)}_{int(separation*1000)}"
            if want(name):
                variants.setdefault(name, []).append((idx, line_seeds(g, idx, center, span, separation)))
    return variants


VOTERS = {"adaptive_tracks","crown_cut_0.18","crown_12mm_cut_0.20","crown_16mm_cut_0.12",
          "persistent_crowns_16mm","persistent_crowns_12mm","fragment_crowns_13mm_0.24"}


def consensus_parts(plant,votes,limit):
    shoots = np.zeros(len(plant),np.int32)
    roles = np.full(len(plant),-1,np.int32)
    next_id = 1
    for idx in groups(plant):
        if not plant[idx[0]]:
            continue
        sig, inv, counts = np.unique(np.column_stack([v[idx] for v in votes]),axis=0,
                                     return_inverse=True,return_counts=True)
        major = np.flatnonzero(counts >= max(2,.002*len(idx)))
        if not len(major):
            major = np.array([counts.argmax()])
        labels = (fcluster(linkage(sig[major],method="average",metric="hamming"),limit,criterion="distance")
                  if len(major)>1 else np.ones(1,int))
        # A rare signature inherits the nearest common voting pattern.
        nearest = np.array([np.count_nonzero(s!=sig[major],axis=1).argmin() for s in sig])
        clusters = labels[nearest[inv]]
        ids, n = np.unique(clusters,return_counts=True)
        order = ids[np.argsort(-n,kind="stable")]
        for rank, label in enumerate(order):
            part = idx[clusters==label]
            shoots[part] = next_id
            roles[part] = rank
            next_id += 1
    return shoots,roles


def csv_output(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def hierarchy_score(ref, plant, shoots, roles, key, plant_rows):
    mask = ref["shoot_score_mask"]
    gt = ref["shoot_instance_code"][mask]
    pr = shoots[mask]
    ids = np.unique(gt[gt > 0])
    totals, rows = score_instances(gt, pr, ids, "shoot", key)
    pmap = {int(r["matched_axis"]):r["gt_id"] for r in plant_rows if r["matched_axis"] != ""}
    prole, parent = {}, {}
    for idx in groups(pr):
        s = pr[idx[0]]
        if s:
            prole[s] = roles[mask][idx[0]]
            parent[s] = pmap.get(plant[mask][idx[0]], -1)
    # Match only to the same parent and role. Tiller numbering within a plant is arbitrary.
    typed = []
    for p in np.unique(ids//10):
        for main in (True, False):
            wanted = ids[(ids//10 == p) & ((ids%10 == 0) == main)]
            if not len(wanted):
                continue
            candidate = [s for s in parent if parent[s] == p and (prole[s] == 0) == main]
            _, rr = score_instances(np.where(np.isin(gt,wanted), gt, 0), np.where(np.isin(pr,candidate),pr,0),
                                    wanted, "main" if main else "tiller", key)
            typed.extend(rr)
    def role_metrics(level):
        ious = np.array([r["matched_iou"] for r in typed if r["level"] == level])
        hits = int(np.sum(ious >= .5))
        count = sum((v == 0) == (level == "main") for v in prole.values())
        return float(ious.mean()), hits, int(count), float(2*hits/(len(ious)+count))
    mi, mh, _, _ = role_metrics("main")
    ti, th, nt, tf = role_metrics("tiller")
    return dict(method=key, shoot_mIoU=totals["mean_iou"], shoots_found=totals["predicted_axes"],
                shoot_F1=totals["f1_at_50"], shoots_matched=totals["true_positive_instances_at_50"],
                main_mIoU=mi, mains_matched=mh, tiller_mIoU=ti, tillers_matched=th,
                predicted_tillers=nt,tiller_F1=tf), rows+typed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Plants-only PLY, in metres with the row along Y")
    parser.add_argument("--output", type=Path, default=OUT/"hierarchical_comparison")
    parser.add_argument("--plant", default=None, help="Use a named plant method for shoot trials")
    parser.add_argument("--shoot", default=None, help="Export one named shoot variant on an unlabelled scan")
    parser.add_argument("--voxel-mm", type=float, default=8, help="Size of the internal 3D sampling grid")
    args = parser.parse_args()
    if args.input and not (args.plant and args.shoot):
        parser.error("Supply --plant and --shoot for inference on another scan")
    out = args.output
    if args.input and out == OUT/"hierarchical_comparison":
        parser.error("Choose a separate --output for another scan")
    out.mkdir(parents=True, exist_ok=True)
    ref = None if args.input else np.load(OUT/"instance_evaluation_points.npz")
    if ref is None:
        pts = xyz(read_ply(args.input))
    else:
        raw = DATA/"output"/"soil_segmentation"/f"{DATASET}_plants_only_nosideband.ply"
        pts = xyz(read_ply(raw)[ref["input_index"]])
        if not np.array_equal(pts, ref["xyz"]):
            raise ValueError("Benchmark point order changed")
    local = pts.astype(float)-pts.min(0)
    if args.voxel_mm <= 0:
        parser.error("--voxel-mm must be positive")
    first, inverse = voxel_index(local, args.voxel_mm/1000)
    g = Geometry(local[first])
    centers = g.row_seeds()[0]
    if not len(centers):
        raise ValueError("No row bases detected")
    cost = blade_direction_cost(g)
    plants = dict(plant_partitions(g, centers, cost))
    scores, details, matches = [], [], {}
    if ref is not None:
        mask = ref["plant_score_mask"]
        gt = ref["plant_id"][mask]
        for name, labels in plants.items():
            score, rows = score_instances(gt, labels[inverse][mask], np.unique(gt[gt>0]), "plant", name)
            scores.append(dict(method=name,plant_mIoU=score["mean_iou"],plant_F1=score["f1_at_50"],
                               matched=score["true_positive_instances_at_50"],predicted=score["predicted_axes"]))
            matches[name] = rows
            details.extend(rows)
        scores.sort(key=lambda s:s["plant_mIoU"],reverse=True)
        csv_output(out/"plant_scores.csv",scores)
        print(scores, flush=True)
    plant_name = args.plant or scores[0]["method"]
    plant = plants[plant_name]
    write_ply(out/"plants.ply",pts,instance_colors(plant[inverse]),{"plant_id":plant[inverse]})
    ensemble = args.shoot is None or args.shoot.startswith("consensus_")
    selected = None if not args.shoot else VOTERS if ensemble else {args.shoot.rsplit("_",1)[0]}
    variants = shoot_markers(g, plant, centers,selected)
    trials = []
    best = {}
    def record(name,shoot,role):
        p, s, r = plant[inverse], shoot[inverse], role[inverse]
        if ref is not None:
            row, individual = hierarchy_score(ref,p,s,r,name,matches[plant_name])
            trials.append(row)
            details.extend(individual)
            print(row, flush=True)
        criteria = {"shoots": row["shoot_mIoU"], "tillers": row["tiller_mIoU"],
                    "tiller_detection": row["tiller_F1"]} if ref is not None else {"shoots":1}
        for kind, value in criteria.items():
            if kind not in best or value > best[kind][0]:
                best[kind] = value, name
                write_ply(out/(kind+".ply"),pts,instance_colors(s),
                          {"plant_id":p,"shoot_instance":s,"shoot_id":r})
    votes = []
    for base, axes in variants.items():
        for suffix, weights in (("surface",g.surface_cost),("blade",cost)):
            if base.startswith("spectral_") and suffix == "blade":
                continue
            name = base+"_"+suffix
            voter = ensemble and base in VOTERS and suffix=="surface"
            if args.shoot and name != args.shoot and not voter:
                continue
            shoot, role = segment_shoots(g, plant, axes, weights)
            if voter:
                votes.append(shoot)
            if args.shoot is None or name == args.shoot:
                record(name,shoot,role)
    if ensemble:
        for limit in (.35,.48,.60,.72):
            name = f"consensus_{limit:.2f}"
            if args.shoot is None or name == args.shoot:
                record(name,*consensus_parts(plant,votes,limit))
    if not best:
        raise ValueError(f"Unknown shoot method {args.shoot}")
    if ref is not None:
        csv_output(out/"shoot_scores.csv",sorted(trials,key=lambda t:-t["tiller_mIoU"]))
        csv_output(out/"per_instance.csv",details)
    (out/"selection.json").write_text(json.dumps(dict(plant=plant_name, best=best,
        voxel_mm=args.voxel_mm, points=len(pts), source=str(args.input or raw)), indent=2))
    print(plant_name,best,flush=True)


if __name__ == "__main__":
    main()

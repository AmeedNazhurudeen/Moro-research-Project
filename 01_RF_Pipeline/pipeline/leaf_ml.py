"""
Learned INDIVIDUAL-LEAF segmentation (Random Forest edge classifier + graph clustering).

Training data: the leaves YOU segmented by hand (data/4_labels/P*-leaf.ply). Each file is a CloudCompare
merge of separate segments; the scalar field 'scalar_Original_cloud_index' is the leaf-segment id.

Idea: build a kNN graph on leaf points. For each graph edge (i,j) a Random Forest predicts
"same leaf?" from local geometry (normals, curvature, height, distance to stem, azimuth around the stem...).
Edges with p >= T are kept; connected components = leaf instances. Tiny pieces are merged into the
neighbour they share most edges with.
  python leaf_ml.py eval     # leave-one-scan-out evaluation on your hand-segmented leaves
  python leaf_ml.py train    # final model + segment every scan  (results/leaf_ml/)
"""
import sys, json, numpy as np, joblib
from pathlib import Path
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
import rfpipe as R

OUT = R.RESULTS / "leaf_ml"; OUT.mkdir(exist_ok=True)
K = 10            # graph neighbours
STAGES = ["P2", "P3", "P4", "P5"]

def load_stage(st):
    f = R.GDIR / R.STAGES[st]
    pts = R.cached_points(f).astype(np.float64)
    d = PlyData.read(str(R.RESULTS / "predictions" / f"{f.stem}__pred.ply"))["vertex"].data
    red = d["red"]; pred = np.where(red == 150, 0, np.where(red == 60, 1, -1))
    seg = np.full(len(pts), -1)
    p = R.LABEL_DIR / f"{st}-leaf.ply"
    if p.exists():
        v = PlyData.read(str(p))["vertex"].data
        xyz = np.c_[v["x"], v["y"], v["z"]]
        dist, ii = cKDTree(pts).query(xyz, k=1, workers=-1)
        ok = dist < 1e-3
        seg[ii[ok]] = v["scalar_Original_cloud_index"].astype(int)[ok]
    return f, pts, pred, seg

def node_features(pts, pred):
    z0 = pts[:, 2].min()
    tree = cKDTree(pts)
    _, nb = tree.query(pts, k=20)
    Q = pts[nb] - pts[nb].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q) / 20
    w, v = np.linalg.eigh(C)
    nrm = v[:, :, 0]; dirn = v[:, :, 2]
    s = w.sum(1) + 1e-12
    curv = w[:, 0] / s; lin = (w[:, 2] - w[:, 1]) / (w[:, 2] + 1e-12); pla = (w[:, 1] - w[:, 0]) / (w[:, 2] + 1e-12)
    st = np.where(pred == 0)[0]
    if len(st) > 50:
        dd, ii = cKDTree(pts[st]).query(pts, k=1)
        vec = pts[:, :2] - pts[st[ii], :2]
        az = np.arctan2(vec[:, 1], vec[:, 0]); rad = np.linalg.norm(vec, axis=1)
        sz = pts[st[ii], 2] - pts[:, 2]
    else:
        dd = rad = np.zeros(len(pts)); az = np.zeros(len(pts)); sz = np.zeros(len(pts))
    return dict(nrm=nrm, dirn=dirn, curv=curv, lin=lin, pla=pla, hag=pts[:, 2] - z0, dst=dd, rad=rad, az=az, sz=sz)

def edge_features(pts, nf, E):
    i, j = E[:, 0], E[:, 1]
    e = pts[j] - pts[i]; d = np.linalg.norm(e, axis=1) + 1e-9; u = e / d[:, None]
    f = [d, np.abs(e[:, 2]), np.linalg.norm(e[:, :2], axis=1)]
    f += [np.abs((nf["nrm"][i] * nf["nrm"][j]).sum(1)), np.abs((nf["dirn"][i] * nf["dirn"][j]).sum(1))]
    f += [np.abs((u * nf["nrm"][i]).sum(1)), np.abs((u * nf["nrm"][j]).sum(1))]
    f += [np.abs((u * nf["dirn"][i]).sum(1)), np.abs((u * nf["dirn"][j]).sum(1))]
    for k in ("curv", "lin", "pla", "hag", "dst", "rad", "sz"):
        a, b = nf[k][i], nf[k][j]; f += [(a + b) / 2, np.abs(a - b)]
    da = np.abs(np.angle(np.exp(1j * (nf["az"][i] - nf["az"][j]))))
    f += [np.cos(da), da]
    return np.column_stack(f).astype(np.float32)

def graph(pts, nodes):
    t = cKDTree(pts[nodes]); _, nb = t.query(pts[nodes], k=K + 1)
    a = np.repeat(np.arange(len(nodes)), K); b = nb[:, 1:].ravel()
    m = a < b; E = np.c_[a, b][m]; E2 = np.c_[b, a][~m]
    E = np.unique(np.vstack([E, np.sort(E2, axis=1)]), axis=0)
    return E

def build(st):
    cache = OUT / f"_g_{st}.npz"
    f, pts, pred, seg = load_stage(st)
    nodes = np.where((pred == 1) | (seg >= 0))[0]
    nf = node_features(pts, pred)
    E = graph(pts, nodes)
    X = edge_features(pts[nodes], {k: v[nodes] for k, v in nf.items()}, E)
    sg = seg[nodes]; a, b = sg[E[:, 0]], sg[E[:, 1]]
    y = np.full(len(E), -1); y[(a >= 0) & (b >= 0)] = (a[(a >= 0) & (b >= 0)] == b[(a >= 0) & (b >= 0)]).astype(int)
    return dict(f=f, pts=pts, nodes=nodes, E=E, X=X, y=y, seg=sg, pred=pred)

def components(n, E, p, T, min_pts=60):
    keep = p >= T
    g = coo_matrix((np.ones(keep.sum()), (E[keep, 0], E[keep, 1])), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    sz = np.bincount(lab)
    small = sz[lab] < min_pts
    if small.any():
        la, lb = lab[E[:, 0]], lab[E[:, 1]]
        m = (la != lb) & (small[E[:, 0]] != small[E[:, 1]])
        sm = np.where(small[E[m, 0]], la[m], lb[m]); ot = np.where(small[E[m, 0]], lb[m], la[m])
        import collections
        sc = collections.defaultdict(float)
        for s_, o_, pp in zip(sm, ot, p[m]): sc[(s_, o_)] += pp
        best = {}
        for (s_, o_), v_ in sc.items():
            if v_ > best.get(s_, (0, -1))[0]: best[s_] = (v_, o_)
        for s_, (v_, o_) in best.items(): lab[lab == s_] = o_
        lab = np.unique(lab, return_inverse=True)[1]
    return lab

def score_instances(pred_lab, seg):
    m = seg >= 0
    gts, gi = np.unique(seg[m], return_inverse=True)
    ps, pi = np.unique(pred_lab[m], return_inverse=True)
    inter = np.zeros((len(gts), len(ps))); np.add.at(inter, (gi, pi), 1)
    gsz = np.bincount(gi)[:, None]
    psz = np.bincount(pred_lab[pred_lab >= 0])[ps][None, :]     # whole predicted component
    iou = inter / (gsz + psz - inter)
    r, c = linear_sum_assignment(-iou)
    return iou[r, c], len(gts)

def make_rf(n=300):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=n, max_depth=18, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42)

def evaluate():
    from sklearn.metrics import roc_auc_score, f1_score
    D = {st: build(st) for st in STAGES}
    fn = R.RESULTS / "reports" / "leaf_ml_eval.json"
    out = json.load(open(fn)) if fn.exists() else {}
    only = sys.argv[2:] or STAGES
    for hold in only:
        tr = [s for s in STAGES if s != hold]
        X = np.vstack([D[s]["X"][D[s]["y"] >= 0] for s in tr]); y = np.concatenate([D[s]["y"][D[s]["y"] >= 0] for s in tr])
        rf = make_rf(200).fit(X, y)
        d = D[hold]; p = rf.predict_proba(d["X"])[:, 1]; m = d["y"] >= 0
        auc = roc_auc_score(d["y"][m], p[m]); res = dict(auc=round(float(auc), 4), n_pos=int((d["y"][m] == 1).sum()), n_neg=int((d["y"][m] == 0).sum()))
        for T in (0.5, 0.85, 0.93):
            lab = components(len(d["nodes"]), d["E"], p, T)
            ious, ng = score_instances(lab, d["seg"])
            res[f"T{T}"] = dict(mean_leaf_iou=round(float(ious.mean()), 4), leaves_iou_ge_0_5=int((ious >= .5).sum()), n_hand_leaves=int(ng))
        out[hold] = res; print(hold, res, flush=True)
    json.dump(out, open(fn, "w"), indent=1)

if __name__ == "__main__":
    if sys.argv[1] == "eval": evaluate()

    if sys.argv[1] == "train":
        D = {st: build(st) for st in STAGES}
        X = np.vstack([D[s]["X"][D[s]["y"] >= 0] for s in STAGES]); y = np.concatenate([D[s]["y"][D[s]["y"] >= 0] for s in STAGES])
        rf = make_rf(300).fit(X, y); joblib.dump(rf, R.RESULTS / "model" / "leaf_edge_rf.joblib", compress=3)
        print("trained on", len(y), "edges (same-leaf", int(y.sum()), "/ different-leaf", int((y == 0).sum()), ")")
        T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.85
        for st in STAGES:
            d = D[st]; p = rf.predict_proba(d["X"])[:, 1]
            lab = components(len(d["nodes"]), d["E"], p, T, min_pts=150)
            full = np.full(len(d["pts"]), -1); full[d["nodes"]] = lab
            rng = np.random.RandomState(3); pal = rng.randint(40, 255, (lab.max() + 2, 3)); col = np.where(full[:, None] >= 0, pal[full], 60).astype(np.uint8)
            R.write_ply(OUT / f"{d['f'].stem}__leaf_instances.ply", d["pts"], col)
            np.save(OUT / f"{d['f'].stem}__leaf_ids.npy", full)
            print(st, "leaf instances:", lab.max() + 1, flush=True)

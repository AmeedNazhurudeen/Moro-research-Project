"""
leaf_tracer.py - Plan D: "tip-persistence midrib tracing + orientation-gated random walker"

WHY a new method.  Plan A/C start one seed per leaf BASE near the stem and let
the leaves grow outward.  All bases sit in a few cm around the stalk, so (1) the
number of seeds is unreliable and (2) wherever two leaves touch, a leaf can be
reached through its neighbour faster than through its own base, and one seed
swallows several leaves.

Plan D turns that around: a leaf is easiest to recognise at its TIP, where
leaves are far apart.

  1  Geodesic distance D from the stalk through the leaf points (crease-aware
     graph: kNN edges whose surface normals disagree are cut).
  2  TIPS = persistent local maxima of D.  Topological persistence (how far D must
     fall before the peak merges into a taller one) separates a real leaf tip
     from a bump on a wavy margin.  One persistent tip = one leaf.  No guess
     about bases, nodes or alternation is needed.
  3  MIDRIB of every leaf = the shortest path from its tip back to the stalk.
     Tips are processed from the farthest inward and a path stops where it meets an
     already traced one, so a leaf can not steal a neighbour's midrib.
  4  FILL the blade around each midrib with a RANDOM WALKER (not nearest-seed
     growth).  Conductance of a kNN edge is reduced when the surface normal changes,
     when the two points lie in different layers (displacement along the normal) and
     with distance.  The cut falls on the weakest contact, so a leaf that touches
     another one at a few points still keeps its own blade.
  5  clean-up (small fragments, unreachable components) as in step 5.

Output of `segment_D` is one label per leaf point (-1 = unassigned) plus the midribs.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


# ─────────────────────────────────────────────────────────────────
def local_frames(P, k=24):
    """unit normal, unit principal axis and surface variation per point (PCA of k nbrs)."""
    _, idx = cKDTree(P).query(P, k=min(k, len(P)), workers=-1)
    Q = P[idx] - P[idx].mean(axis=1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q) / Q.shape[1]
    w, v = np.linalg.eigh(C)
    return v[:, :, 0], v[:, :, 2], w[:, 0] / np.maximum(w.sum(axis=1), 1e-12)


def knn_edges(P, k, max_edge):
    n = len(P)
    k = min(k, n - 1)
    d, idx = cKDTree(P).query(P, k=k + 1, workers=-1)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].ravel()
    dd = d[:, 1:].ravel()
    keep = dd <= max_edge
    return rows[keep], cols[keep], dd[keep]


def sym(rows, cols, w, n):
    g = coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
    return g.maximum(g.T).tocsr()


# ─────────────────────────────────────────────────────────────────
def persistent_tips(g, D, tau, min_D):
    """Persistent maxima of the function D on graph g (union-find sweep from the top).
    Returns [(node, persistence)] with persistence >= tau and D[node] >= min_D."""
    n = len(D)
    fin = np.isfinite(D)
    order = np.where(fin)[0]
    order = order[np.argsort(-D[order], kind="stable")]
    rank = np.full(n, -1, dtype=np.int64)
    rank[order] = np.arange(len(order))
    parent = np.arange(n)
    peak = np.arange(n)
    indptr, indices = g.indptr, g.indices

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    out = []
    for v in order:
        rv = rank[v]
        comps = set()
        for u in indices[indptr[v]:indptr[v + 1]]:
            ru = rank[u]
            if 0 <= ru < rv:
                comps.add(find(u))
        if not comps:
            continue
        comps = sorted(comps, key=lambda c: -D[peak[c]])
        elder = comps[0]
        for c in comps[1:]:
            out.append((int(peak[c]), float(D[peak[c]] - D[v])))
            parent[c] = elder
        parent[v] = elder
    survivors = {find(v) for v in order}
    for c in survivors:
        out.append((int(peak[c]), np.inf))
    return [(t, p) for t, p in out if p >= tau and D[t] >= min_D]


def trace_midribs(pred, tips):
    """Walk predecessors tip->stalk. tips sorted farthest first. Returns label array and paths."""
    n = len(pred)
    lab = np.full(n, -1, dtype=np.int64)
    paths = []
    for j, t in enumerate(tips):
        path, v = [], int(t)
        while v >= 0 and lab[v] < 0:
            lab[v] = j
            path.append(v)
            v = int(pred[v])
        paths.append(path)
    return lab, paths


def random_walker(W, seed_idx, seed_lab, K, eps=1e-9):
    """Dirichlet random walker probabilities, one column per label."""
    n = W.shape[0]
    deg = np.asarray(W.sum(axis=1)).ravel()
    Lap = (diags(deg) - W).tocsr()
    is_seed = np.zeros(n, bool)
    is_seed[seed_idx] = True
    U = np.where(~is_seed)[0]
    prob = np.zeros((n, K))
    M = np.zeros((len(seed_idx), K))
    M[np.arange(len(seed_idx)), seed_lab] = 1.0
    prob[seed_idx] = M
    if len(U) == 0:
        return prob
    Luu = Lap[U][:, U].tocsc() + eps * diags(np.ones(len(U))).tocsc()
    Lus = Lap[U][:, seed_idx]
    B = -(Lus @ M)
    X = splu(Luu).solve(np.asarray(B))
    prob[U] = X
    return prob


# ─────────────────────────────────────────────────────────────────
def segment_D(L, S, cl, cfg):
    """L leaf points, S stem points, cl centreline f(z)->xy. Returns dict."""
    n = len(L)
    N, T, _ = local_frames(L, cfg["frame_k"])
    r, c, d = knn_edges(L, cfg["graph_k"], cfg["max_edge"])

    # normal agreement and layer separation for every candidate edge
    cn = np.abs((N[r] * N[c]).sum(axis=1)).clip(0, 1)
    ang = np.arccos(cn)
    dv = L[c] - L[r]
    dp = 0.5 * (np.abs((dv * N[r]).sum(axis=1)) + np.abs((dv * N[c]).sum(axis=1)))

    # graph for distances: true lengths, creases removed
    keep = ang <= np.deg2rad(cfg["crease_deg"])
    lr = cfg.get("layer_ratio")
    if lr:      # edge that mostly runs ALONG the normal = a jump between stacked layers
        keep &= ~((dp > lr * d) & (d > cfg.get("layer_min_d", 0.005)))
    g_len = sym(r[keep], c[keep], d[keep], n)
    # graph for the random walker: conductances
    w = (np.exp(-(d / cfg["sig_d"]) ** 2) * np.exp(-(ang / np.deg2rad(cfg["sig_a"])) ** 2)
         * np.exp(-(dp / cfg["sig_p"]) ** 2)) + 1e-7
    g_rw = sym(r, c, w, n)
    g_plain = sym(r, c, d, n)

    # roots: leaf points touching the labelled stalk. The extrapolated centreline is only
    # used below the top of the stalk, otherwise a whorl of upright leaves (all within a
    # few cm of the axis) would be rooted along its whole length and never form a tip.
    c_xy = cl(L[:, 2])
    d_cl = np.linalg.norm(L[:, :2] - c_xy, axis=1)
    rr = cfg.get("root_radius", cfg["att_radius"])
    if len(S) >= 30:
        d_st, _ = cKDTree(S).query(L, k=1, workers=-1)
        near = d_st <= rr
        if cfg.get("root_centreline", True):
            near |= (d_cl <= rr) & (L[:, 2] <= S[:, 2].max())
    else:
        near = d_cl <= rr
    roots = np.where(near)[0]
    if len(roots) == 0:
        roots = np.array([int(np.argmin(L[:, 2]))])

    D, pred, _src = dijkstra(g_len, directed=False, indices=roots, min_only=True,
                             return_predecessors=True)
    selector = cfg.get("tip_selector")
    if selector is not None:
        # learned tip verifier: generate generous candidates, then let the model keep the real tips
        cands = persistent_tips(g_len, D, cfg.get("tip_cand_persist", 0.03), cfg.get("tip_cand_min_len", 0.06))
        ctx = dict(L=L, S=S, cl=cl, D=D, roots=roots, N=N, T=T, g_len=g_len, cfg=cfg)
        tips = selector(ctx, cands)
    else:
        tips = persistent_tips(g_len, D, cfg["tip_persist"], cfg["tip_min_len"])
    tips.sort(key=lambda t: -D[t[0]])
    tip_nodes = [t for t, _ in tips]
    out = {"g_len": g_len, "g_plain": g_plain, "g_rw": g_rw, "D": D, "roots": roots, "tips": tip_nodes}
    if not tip_nodes:
        out.update(ll=np.full(n, -1), seeds={}, paths=[])
        return out

    seed_lab, paths = trace_midribs(pred, tip_nodes)
    seed_idx = np.where(seed_lab >= 0)[0]
    K = len(tip_nodes)
    # components that hold no seed cannot be solved
    _, cc = connected_components(g_rw, directed=False)
    has = np.zeros(cc.max() + 1, bool)
    has[cc[seed_idx]] = True
    ok = has[cc]
    ll = np.full(n, -1, dtype=np.int64)
    sub = np.where(ok)[0]
    remap = -np.ones(n, dtype=np.int64)
    remap[sub] = np.arange(len(sub))
    Wsub = g_rw[sub][:, sub]
    sidx = remap[seed_idx]
    if cfg.get("fill", "rw") == "geo":      # ablation: nearest midrib along the graph
        dd, _, srcn = dijkstra(g_len[sub][:, sub], directed=False, indices=sidx, min_only=True,
                               return_predecessors=True)
        sl = np.full(len(sub), -1, dtype=np.int64)
        okk = np.isfinite(dd)
        lut = dict(zip(sidx.tolist(), seed_lab[seed_idx].tolist()))
        sl[okk] = np.array([lut[int(x)] for x in srcn[okk]])
        lab_sub = sl
    else:
        prob = random_walker(Wsub, sidx, seed_lab[seed_idx], K)
        lab_sub = prob.argmax(axis=1)
        lab_sub[prob.max(axis=1) < 1e-6] = -1
    ll[sub] = lab_sub
    out.update(ll=ll, paths=paths, tip_persist=[p for _, p in tips])
    return out


# ─────────────────────────────────────────────────────────────────
def refine_stem(P, stem, cl, cfg):
    """Move sheath / stalk chunks that the classifier called LEAF back to STEM.
    Candidates: leaf points within `stem_r` of the stalk axis, below the top of the labelled
    stalk, whose local surface is elongated VERTICALLY (|principal axis . z| > vert_min).
    Upright whorl leaves above the stalk top are never touched."""
    if stem.sum() < 30:
        return stem
    z_top = P[stem, 2].max()
    c_xy = cl(P[:, 2])
    r = np.linalg.norm(P[:, :2] - c_xy, axis=1)
    cand = np.where(~stem & (r <= cfg["stem_r"]) & (P[:, 2] <= z_top))[0]
    if len(cand) == 0:
        return stem
    tree = cKDTree(P)
    _, idx = tree.query(P[cand], k=min(cfg["frame_k"], len(P)), workers=-1)
    Q = P[idx] - P[idx].mean(axis=1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q) / Q.shape[1]
    w, v = np.linalg.eigh(C)
    vert = np.abs(v[:, 2, 2])            # z-component of the principal axis
    elong = w[:, 2] / np.maximum(w[:, 1], 1e-12)
    moved = cand[(vert >= cfg["vert_min"]) & (elong >= cfg["elong_min"])]
    any_r = cfg.get("stem_any_r", 0)
    if any_r:        # hard core: anything this close to the axis below the stalk top is stalk/sheath
        moved = np.union1d(moved, cand[r[cand] <= any_r])
    out = stem.copy()
    out[moved] = True
    return out

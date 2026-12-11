"""
synth_maize.py - SYNTHETIC maize plants with known leaf ids (a benchmark, not real data).

Why: there are no hand-labelled individual leaves yet, so real leaf accuracy can
not be measured. A synthetic plant has exact ground truth, so every method can be
scored with the same IoU / precision / recall used for real labels, and failure
modes (crossing leaves, tight whorl, stem/leaf label noise) can be dialled in.

What is modelled (all sizes in metres, sampled at 4 mm like the real voxel cloud)
  * a slightly leaning stalk, nodes closer together near the top (the whorl)
  * alternate phyllotaxis (leaves ~180 deg apart + jitter), sheath wrapping the stalk
  * blade: midrib arching in a vertical plane (stiff and steep when young, drooping
    when old), lanceolate width profile, U-shaped cross-section, wavy margin, twist
  * scanner: 3 mm position noise, random occlusion blobs
  * imperfect random-forest labels: stem/leaf flipped in blobs near the stalk,
    like the real model does at the sheath/stalk junction

Ground truth: gt_leaf[i] = leaf id for blade and sheath points, -1 for stalk.
Claim made with it: relative ranking of methods on a controlled problem. It does NOT
prove real-field accuracy (see README / final report).
"""
import numpy as np

STEP = 0.004


def _frame(theta, alpha, twist):
    """tangent T, width direction B, normal N for a midrib pointing at elevation
    `alpha` in the vertical plane of azimuth `theta`, blade twisted by `twist`."""
    ur = np.array([np.cos(theta), np.sin(theta), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    T = np.cos(alpha) * ur + np.sin(alpha) * ez
    n_plane = np.cross(ur, ez)                     # horizontal, perpendicular to the plane
    N0 = np.cross(T, n_plane)
    B = np.cos(twist) * n_plane + np.sin(twist) * N0
    N = np.cross(T, B)
    return T, B, N


def make_plant(seed, n_leaves=None, whorl=True, noise=0.003, label_noise=True, dense_whorl=1.0):
    rng = np.random.default_rng(seed)
    n = int(n_leaves or rng.integers(6, 12))
    Hs = rng.uniform(0.35, 0.75)                    # stalk height
    stem_r = rng.uniform(0.011, 0.017)
    lean = rng.normal(0, 0.05, 2)                   # xy drift per metre of height

    def axis(z):
        return np.array([lean[0] * z, lean[1] * z])

    P, kind, lid = [], [], []                       # kind 0 stalk, 1 sheath, 2 blade

    # stalk (surface of a cylinder)
    for z in np.arange(0, Hs, STEP):
        m = max(int(2 * np.pi * stem_r / STEP), 6)
        a = rng.uniform(0, 2 * np.pi, m)
        c = axis(z)
        P.append(np.column_stack([c[0] + stem_r * np.cos(a), c[1] + stem_r * np.sin(a),
                                  np.full(m, z)]))
        kind += [0] * m; lid += [-1] * m

    th0 = rng.uniform(0, 2 * np.pi)
    true_len = []
    for i in range(n):
        t = i / max(n - 1, 1)
        z_node = Hs * (0.04 + 0.80 * (1 - (1 - t) ** (1.0 + 0.6 * dense_whorl)))
        theta = th0 + i * np.pi + rng.normal(0, 0.4)
        ls = rng.uniform(0.05, 0.11) * (0.6 + 0.4 * (1 - t))        # sheath length
        z_c = z_node + ls
        # sheath: partial wrap around the stalk
        for z in np.arange(z_node, z_c, STEP):
            m = int(1.6 * np.pi * stem_r / STEP) + 2
            a = theta + rng.uniform(-0.8 * np.pi, 0.8 * np.pi, m)
            r = stem_r + 0.003
            c = axis(z)
            P.append(np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(m, z)]))
            kind += [1] * m; lid += [i] * m
        # blade
        L = float(np.clip(0.30 + 0.40 * np.sin(np.pi * (0.10 + 0.75 * t)) + rng.normal(0, 0.04), 0.2, 0.8))
        true_len.append(L)
        a0 = np.deg2rad(40 + 48 * t + rng.normal(0, 6))
        beta = np.deg2rad(max(150 - 105 * t + rng.normal(0, 15), 25))
        drift = rng.normal(0, 0.3)
        twist_max = rng.normal(0, 0.5)
        wmax = rng.uniform(0.04, 0.085) * (0.7 + 0.3 * np.sin(np.pi * (0.1 + 0.8 * t)))
        phase = rng.uniform(0, 6.28)
        pos = np.array([*axis(z_c), z_c]) + np.array([np.cos(theta), np.sin(theta), 0]) * stem_r
        ss = np.arange(0, L, STEP)
        for s in ss:
            f = s / L
            alpha = a0 - beta * f ** 1.7
            th = theta + drift * f
            T, B, N = _frame(th, alpha, twist_max * f ** 1.5)
            if f < 0.35:
                w = wmax * (f / 0.35) ** 0.55
            else:
                w = wmax * ((1 - f) / 0.65) ** 0.75
            w = max(w, 0.004)
            u = np.arange(-w / 2, w / 2 + 1e-9, STEP)
            if len(u) == 0:
                u = np.array([0.0])
            lift = 5.0 * u ** 2 + 0.003 * (np.abs(u) / (w / 2 + 1e-9)) * np.sin(30 * s + phase)
            Q = pos[None, :] + u[:, None] * B[None, :] + lift[:, None] * N[None, :]
            P.append(Q); kind += [2] * len(u); lid += [i] * len(u)
            pos = pos + T * STEP

    pts = np.vstack(P)
    kind = np.array(kind); lid = np.array(lid)
    pts = pts + rng.normal(0, noise, pts.shape)

    # occlusion: drop points in blobs
    from scipy.spatial import cKDTree
    keep = np.ones(len(pts), bool)
    tree = cKDTree(pts)
    for c in pts[rng.choice(len(pts), 10, replace=False)]:
        idx = tree.query_ball_point(c, 0.035)
        idx = np.array(idx)
        keep[idx[rng.random(len(idx)) < 0.75]] = False
    # thin out to ~4mm voxel density (random 70%)
    keep &= rng.random(len(pts)) < 0.8
    pts, kind, lid = pts[keep], kind[keep], lid[keep]

    stem_gt = kind == 0
    stem_pred = stem_gt.copy()
    if label_noise:
        # random-forest-like errors: blobs near the stalk flip class
        tree = cKDTree(pts)
        near = np.where(kind <= 1)[0]
        for _ in range(14):
            c = pts[rng.choice(near)]
            idx = np.array(tree.query_ball_point(c, 0.03))
            flip = idx[rng.random(len(idx)) < 0.8]
            # sheath points are 50/50, stalk points mostly flip to leaf, blade near stalk to stem
            stem_pred[flip] = ~stem_pred[flip]
        # sheath mostly called leaf, as in the real predictions
        sh = np.where(kind == 1)[0]
        stem_pred[sh[rng.random(len(sh)) < 0.15]] = True
    return {"pts": pts, "stem": stem_pred, "gt_leaf": np.where(kind == 0, -1, lid),
            "stem_gt": stem_gt, "n_leaves": n, "kind": kind, "true_len": np.array(true_len)}


def gt_index_lists(pl):
    """list of index arrays, one per ground-truth leaf (only points the labeller calls leaf
    plus stalk-called-leaf are NOT included: truth is about real leaf tissue)."""
    ids = [i for i in np.unique(pl["gt_leaf"]) if i >= 0]
    return [np.where(pl["gt_leaf"] == i)[0] for i in ids]

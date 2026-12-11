"""M2: stem axis + leaf junction nodes per plant per scan."""
import csv
import numpy as np
from scipy.ndimage import median_filter
import lm_data as L
import lm_tracks as T
import rfpipe as R

R_IN, R_OUT = 0.025, 0.06      # radial window for junction detection
BIN = 0.01


def axis_for(pts, stem_idx):
    """z -> xy centre line from the plant's stem points, 3 cm slices, linear extrapolation held constant."""
    p = pts[stem_idx]
    z0, z1 = p[:, 2].min(), p[:, 2].max()
    zs, cs = [], []
    for z in np.arange(z0, z1 + 0.03, 0.03):
        q = p[(p[:, 2] >= z) & (p[:, 2] < z + 0.03)]
        if len(q) >= 8:
            zs.append(z + 0.015); cs.append(np.median(q[:, :2], axis=0))
    if len(zs) < 2:
        return None
    zs = np.array(zs); cs = np.array(cs)
    cs = np.c_[median_filter(cs[:, 0], 3, mode="nearest"), median_filter(cs[:, 1], 3, mode="nearest")]
    return zs, cs


def axis_xy(ax, z):
    return np.c_[np.interp(z, ax[0], ax[1][:, 0]), np.interp(z, ax[0], ax[1][:, 1])]


def nodes_for(pts, leaf_idx, ax, zmax):
    """junctions: leaf points in a 2.5-6 cm ring around the axis, 1 cm bins, clustered by (z, azimuth)."""
    P = pts[leaf_idx]
    c = axis_xy(ax, P[:, 2])
    dxy = P[:, :2] - c
    r = np.linalg.norm(dxy, axis=1)
    m = (r > R_IN) & (r < R_OUT) & (P[:, 2] > ax[0].min() - 0.02)
    if m.sum() < 5:
        return []
    z = P[m, 2]; th = np.arctan2(dxy[m, 1], dxy[m, 0]); rr = r[m]
    # 3 azimuth sectors per... use 12 sectors of 30 deg; a node = run of bins with points in a sector
    sec = ((th + np.pi) / (2 * np.pi) * 12).astype(int) % 12
    zb = ((z - ax[0].min()) / BIN).astype(int)
    nodes = []
    for s in range(12):
        sel = sec == s
        if not sel.any(): continue
        zbs = np.unique(zb[sel])
        # runs of occupied bins with count >= 3 points
        cnt = {b: int((zb[sel] == b).sum()) for b in zbs}
        bins = sorted(b for b in zbs if cnt[b] >= 2)
        runs = []
        for b in bins:
            if runs and b - runs[-1][-1] <= 3: runs[-1].append(b)
            else: runs.append([b])
        for run in runs:
            if len(run) >= 4:
                mm = sel & (zb >= run[0]) & (zb <= run[-1])
                nodes.append(dict(z=float(np.median(z[mm])), theta=float(np.median(th[mm])), n=int(mm.sum()),
                                  r=float(np.median(rr[mm])), pt=None))
    nodes.sort(key=lambda d: d["z"])
    # merge nodes closer than 4 cm in z AND within 60 deg azimuth
    merged = []
    for nd in nodes:
        if merged and abs(nd["z"] - merged[-1]["z"]) < 0.04 and abs(np.angle(np.exp(1j * (nd["theta"] - merged[-1]["theta"])))) < 1.1:
            a = merged[-1]; w = a["n"] + nd["n"]
            a["z"] = (a["z"] * a["n"] + nd["z"] * nd["n"]) / w; a["n"] = w
        else:
            merged.append(dict(nd))
    for k, nd in enumerate(merged):
        nd["rank"] = k + 1
        c0 = axis_xy(ax, np.array([nd["z"]]))[0]
        nd["pt"] = [float(c0[0] + nd["r"] * np.cos(nd["theta"])), float(c0[1] + nd["r"] * np.sin(nd["theta"])), nd["z"]]
    return merged


def plant_assign(st):
    import pickle, step4_plant_instances as S4
    f = L.CACHE / f"assign_{st}.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    d = L.load(st)
    a = S4.geodesic_assign(d["pts"], d["seeds"])
    pickle.dump(a, open(f, "wb")); return a


def run_all():
    scans, master, seen, shifts, stats, rows = T.build()
    res = {}
    for st in L.SCANS:
        d = L.load(st); pts, cls = d["pts"], d["cls"]
        assign = plant_assign(st)
        # seed index in d["seeds"] for each kept base
        kept = scans[st]["kept"]
        tab = []
        for ti in sorted(seen):
            if st not in seen[ti]: continue
            si = kept[seen[ti][st]]
            m = np.where(assign == si)[0]
            stem = d["seeds"][si]
            ax = axis_for(pts, stem)
            if ax is None: continue
            leaf = m[cls[m] != R.CLASS_STEM]
            nodes = nodes_for(pts, leaf, ax, pts[m, 2].max())
            res[(st, ti)] = dict(ax=ax, nodes=nodes, plant_idx=m, seed=si, n_pts=len(m))
            for nd in nodes:
                tab.append(dict(scan=st, track_id=f"T{ti+1:02d}", rank=nd["rank"], z=round(nd["z"] - ax[0].min(), 3),
                                theta_deg=round(np.degrees(nd["theta"]), 1), n_pts=nd["n"]))
        with open(L.OUT / f"nodes_{st}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["scan", "track_id", "rank", "z", "theta_deg", "n_pts"]); w.writeheader(); w.writerows(tab)
    return scans, master, seen, shifts, res


if __name__ == "__main__":
    scans, master, seen, shifts, res = run_all()
    for st in L.SCANS:
        cnt = [len(v["nodes"]) for (s, t), v in res.items() if s == st]
        print(st, "plants", len(cnt), "nodes per plant", cnt)

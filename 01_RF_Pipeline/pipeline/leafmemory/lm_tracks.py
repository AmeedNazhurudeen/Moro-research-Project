"""M3 (plants): cross-date plant tracks from stem bases. Residual shift estimate + Hungarian with a gate."""
import csv
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import lm_data as L

GATE = 0.08


def estimate_shift(master, bases, iters=5):
    s = np.zeros(2)
    for _ in range(iters):
        t = cKDTree(master)
        d, i = t.query(bases + s)
        ok = d < 0.15
        if ok.sum() < 3: break
        s = s + np.median(master[i[ok]] - (bases[ok] + s), axis=0)
    return s


def match(master, bases, gate=GATE):
    """Hungarian on distance, gated. Returns pairs (track_idx, base_idx)."""
    C = np.linalg.norm(master[:, None] - bases[None], axis=2)
    C2 = np.where(C > gate, 1e3, C)
    r, c = linear_sum_assignment(C2)
    return [(a, b) for a, b in zip(r, c) if C[a, b] <= gate]


def dedupe(b, gap=0.12):
    """drop a stem cluster that sits within `gap` of a taller/larger one (debris or split stalk)."""
    keep = []
    order = np.argsort(-(b[:, 3] - b[:, 2]))      # tallest first
    for i in order:
        if all(np.linalg.norm(b[i, :2] - b[j, :2]) > gap for j in keep):
            keep.append(i)
    return sorted(keep)


def build():
    scans = {}
    for st in L.SCANS:
        d = L.load(st); b = L.seed_bases(d)
        k = dedupe(b)
        scans[st] = dict(bases=b[k], kept=k, raw=len(b))
    order = ["P3", "P2", "P4", "P5"]
    master = scans["P3"]["bases"][:, :2].copy()
    first = {i: "P3" for i in range(len(master))}
    seen = {i: {} for i in range(len(master))}
    for i, k in enumerate(range(len(master))):
        seen[i]["P3"] = i
    shifts = {"P3": np.zeros(2)}
    stats = {}
    for st in order[1:]:
        b = scans[st]["bases"][:, :2]
        s = estimate_shift(master, b); shifts[st] = s
        pairs = match(master, b + s)
        used = set()
        for ti, bi in pairs:
            seen[ti][st] = bi; used.add(bi)
        n_new = 0
        for bi in range(len(b)):
            if bi not in used:
                master = np.vstack([master, b[bi] + s]); ti = len(master) - 1
                seen[ti] = {st: bi}; first[ti] = st; n_new += 1
        stats[st] = dict(bases=len(b), matched=len(pairs), new=n_new, shift=np.round(s, 3).tolist())
    ranks = np.argsort(np.argsort(master[:, 1]))
    rows = []
    for ti in range(len(master)):
        for st in L.SCANS:
            if st in seen[ti]:
                bi = seen[ti][st]; bs = scans[st]["bases"][bi]
                rows.append(dict(track_id=f"T{ti+1:02d}", scan=st, base_x=bs[0], base_y=bs[1], matched=1, source="observed"))
            else:
                rows.append(dict(track_id=f"T{ti+1:02d}", scan=st, base_x=master[ti, 0] - shifts.get(st, 0)[0] if st in shifts else master[ti,0],
                                 base_y=master[ti, 1] - shifts.get(st, 0)[1] if st in shifts else master[ti,1], matched=0, source="remembered"))
    return scans, master, seen, shifts, stats, rows


def main():
    scans, master, seen, shifts, stats, rows = build()
    with open(L.OUT / "tracks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("tracks", len(master)); print(stats)
    for st in L.SCANS:
        print(st, "observed", sum(1 for t in seen if st in seen[t]), "of", len(master), "raw seeds", scans[st]["raw"], "after dedupe", len(scans[st]["bases"]))
    return scans, master, seen, shifts, stats, rows


if __name__ == "__main__":
    main()

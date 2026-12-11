"""Phase 5/6: tables, ply outputs, cross-date leaf identity, ownership analysis, ablations, figures, report.json."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import lm_data as L
import lm_obs as O
import lm_memory as M
import lm_eval as V
import rfpipe as R
import real_gt as G
import step5_leaf_instances as S5

OUT = L.OUT
PAL = S5.PALETTE
VOX2 = 0.004 ** 2


def hexrgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def match_leaves(la, lb, skip=0.15, back=0.05):
    """order-preserving DP on insertion height; returns list of (ia, ib)."""
    A = [l["ins_z"] for l in la]
    B = [l["ins_z"] for l in lb]
    n, m = len(A), len(B)
    D = np.zeros((n + 1, m + 1))
    bt = np.zeros((n + 1, m + 1), int)
    for i in range(1, n + 1):
        D[i, 0] = i * skip
        bt[i, 0] = 1
    for j in range(1, m + 1):
        D[0, j] = j * skip
        bt[0, j] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dz = B[j - 1] - A[i - 1]
            c = abs(dz) if dz > -back else 1.0
            opts = (D[i - 1, j - 1] + c, D[i - 1, j] + skip, D[i, j - 1] + skip)
            k = int(np.argmin(opts))
            D[i, j] = opts[k]
            bt[i, j] = k
    i, j, pairs = n, m, []
    while i > 0 or j > 0:
        k = bt[i, j]
        if i > 0 and j > 0 and k == 0:
            if abs(B[j - 1] - A[i - 1]) <= skip:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or k == 1):
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def main():
    obs = M.chain()                                   # default (pre-specified) LeafMemory
    plain = {st: O.observe(st) for st in L.SCANS}
    rep = {}
    variants = {"plain (B4: no time memory)": plain,
                "LeafMemory default (cap n+3)": obs,
                "ablation: prior only (no cap)": M.chain(dict(use_cap=False)),
                "ablation: cap only (no prior)": M.chain(dict(use_prior=False)),
                "exploratory: cap n+5": M.chain(dict(MAX_NEW=5))}
    rep["scores"] = {}
    for nm, ob in variants.items():
        rep["scores"][nm] = {}
        for st in L.SCANS:
            r = V.score_scan(st, V.full_labels(st, ob[st]))
            rep["scores"][nm][st] = dict(mean_iou=round(r["mean_iou"], 3), found=r["tp"], merged=r["merged"], split=r["split"])
    b1 = json.load(open(OUT / "baseline_B1_dbscan.json"))["0.015"]
    rep["scores"]["B1 DBSCAN (eps 1.5 cm)"] = {s: dict(mean_iou=v["iou"], found=v["found"], merged=v["merged"], split=v["split"]) for s, v in b1.items()}

    # cross-date leaf identity and leaf tables
    pairs_all = []
    prev = None
    for st in L.SCANS:
        rows = []
        for ti, o in obs[st].items():
            leaves = sorted(o["leaves"], key=lambda l: l["ins_z"])
            matched = {}
            la = []
            if prev and ti in obs[prev]:
                la = sorted(obs[prev][ti]["leaves"], key=lambda l: l["ins_z"])
                pr = match_leaves(la, leaves)
                matched = {ib: ia for ia, ib in pr}
                for ia, ib in pr:
                    pairs_all.append((la[ia]["length"], leaves[ib]["length"]))
                for ia in set(range(len(la))) - set(matched.values()):
                    rows.append(dict(scan=st, track_id=f"T{ti+1:02d}", node_rank=ia + 1, leaf_id="", n_points=0, geodesic_length="",
                                     width="", area_proxy="", confidence="", status="remembered_only"))
            for k, lf in enumerate(leaves):
                area = len(lf["nodes"]) * VOX2
                width = area / max(lf["length"], 1e-3)
                grew = (k not in matched) or lf["length"] >= 0.9 * la[matched[k]]["length"]
                conf = 0.5 * min(len(lf["nodes"]) / 600, 1) + 0.5 * (1.0 if grew else 0.3)
                status = "observed" if (prev is None or k in matched or not la) else "new"
                rows.append(dict(scan=st, track_id=f"T{ti+1:02d}", node_rank=k + 1, leaf_id=f"{st}_T{ti+1:02d}_L{k+1:02d}",
                                 n_points=len(lf["nodes"]), geodesic_length=round(lf["length"], 3), width=round(width, 3),
                                 area_proxy=round(area, 4), confidence=round(conf, 2), status=status))
        with open(OUT / f"{st}__leaf_table.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        d = L.load(st)
        pts = d["pts"]
        lab = V.full_labels(st, obs[st])
        m = lab >= 0
        R.write_ply(OUT / f"{st}__leaf_ids.ply", pts[m], np.array([hexrgb(PAL[l % len(PAL)]) for l in lab[m]], np.uint8))
        own = np.full(len(pts), -1)
        for ti, o in obs[st].items():
            own[o["plant_idx"]] = ti
        mo = own >= 0
        R.write_ply(OUT / f"{st}__plant_owner.ply", pts[mo], np.array([hexrgb(PAL[t % len(PAL)]) for t in own[mo]], np.uint8))
        prev = st
    grow = [lb >= 0.9 * la_ for la_, lb in pairs_all]
    rep["temporal"] = dict(matched_leaf_pairs=len(pairs_all),
                           share_length_not_shrinking_more_than_10pct=round(float(np.mean(grow)), 3) if grow else None)

    # ownership: geodesic owner vs nearest stem on hand-labelled leaves
    own_rows, dis, tot = [], 0, 0
    for st in L.SCANS:
        d = L.load(st)
        pts = d["pts"]
        gt = G.clean_gt(d["gt"])
        tis = list(obs[st].keys())
        bases = np.array([obs[st][t]["base"][:2] for t in tis])
        own = np.full(len(pts), -1)
        for ti, o in obs[st].items():
            own[o["plant_idx"]] = ti
        tree = cKDTree(bases)
        for u in np.unique(gt[gt >= 0]):
            ix = np.where(gt == u)[0]
            ok = own[ix] >= 0
            g_own = int(np.bincount(own[ix][ok]).argmax()) if ok.any() else -1
            ns = np.array(tis)[tree.query(pts[ix, :2])[1]]
            n_own = int(np.bincount(ns).argmax())
            tot += 1
            dis += int(n_own != g_own)
            own_rows.append(dict(scan=st, leaf_segment_id=int(u), n_points=len(ix),
                                 inferred_track_geodesic=f"T{g_own+1:02d}" if g_own >= 0 else "?",
                                 nearest_stem_track=f"T{n_own+1:02d}",
                                 share_points_nearest_stem_differs=round(float((ns != g_own).mean()), 2), true_track_id="?"))
    with open(OUT / "leaf_owner_gt.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(own_rows[0]))
        w.writeheader()
        w.writerows(own_rows)
    rep["ownership"] = dict(hand_leaves=tot, owner_differs_nearest_stem_vs_geodesic=dis,
                            note="no independent owner ground truth; true_track_id is '?' for the user to fill")

    # figures
    names = ["B1 DBSCAN (eps 1.5 cm)", "plain (B4: no time memory)", "LeafMemory default (cap n+3)",
             "ablation: prior only (no cap)", "ablation: cap only (no prior)", "exploratory: cap n+5"]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=170)
    w = 0.13
    for i, nm in enumerate(names):
        ax.bar(np.arange(3) + i * w, [rep["scores"][nm][s]["mean_iou"] for s in ("P3", "P4", "P5")], w, label=nm)
    ax.set_xticks(np.arange(3) + 2.5 * w)
    ax.set_xticklabels(["P3 (tuning)", "P4 (held out)", "P5 (held out)"])
    ax.set_ylabel("mean per-leaf IoU")
    ax.legend(fontsize=6.5, ncol=2)
    ax.set_title("LeafMemory vs baselines and ablations on real hand leaves")
    fig.tight_layout()
    fig.savefig(OUT / "fig_ablation.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=170)
    for ti in range(25):
        for k in range(1, 7):
            xs, ys = [], []
            for st in L.SCANS:
                if ti in obs[st]:
                    ls = sorted(obs[st][ti]["leaves"], key=lambda l: l["ins_z"])
                    if len(ls) >= k:
                        xs.append(L.DAYS[st])
                        ys.append(ls[k - 1]["length"])
            if len(xs) >= 3:
                ax.plot(xs, ys, lw=0.8, alpha=0.5, color=PAL[k % len(PAL)])
    ax.set_xlabel("day (from 2023-06-01)")
    ax.set_ylabel("midrib length, leaf of node rank k [m]")
    ax.set_title("Leaf length by node rank over the 4 dates (colour = rank)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_growth_curves.png")
    plt.close(fig)

    fig, axs = plt.subplots(len(L.SCANS), 1, figsize=(14, 9), dpi=120)
    for a, st in zip(axs, L.SCANS):
        d = L.load(st)
        lab = V.full_labels(st, obs[st])
        m = lab >= 0
        a.scatter(d["pts"][m, 1], d["pts"][m, 2], s=0.2, c=[PAL[l % len(PAL)] for l in lab[m]], linewidths=0)
        a.set_aspect("equal")
        a.set_title(f"{st} {L.DATES[st]}: LeafMemory leaves", fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "fig_row_side_view.png")
    plt.close(fig)

    of = OUT / "occlusion_stress.json"
    if of.exists():
        o = json.load(open(of))
        curve = {}
        for nm in ("plain", "memory"):
            for fr in sorted({r["frac"] for r in o}):
                rr = [r[nm]["found"] for r in o if r["frac"] == fr and "found" in r.get(nm, {})]
                curve.setdefault(nm, {})[fr] = round(float(np.mean(rr)), 3) if rr else None
        rep["occlusion"] = dict(n_cases=len(o), found_rate=curve)
        fig, ax = plt.subplots(figsize=(5, 3.6), dpi=170)
        for nm, c in curve.items():
            ax.plot(list(c.keys()), list(c.values()), marker="o", label=nm)
        ax.set_xlabel("fraction of the leaf deleted")
        ax.set_ylabel("leaf still found (IoU>=0.5)")
        ax.set_ylim(0, 1.05)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "fig_occlusion.png")
        plt.close(fig)
    json.dump(rep, open(OUT / "report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

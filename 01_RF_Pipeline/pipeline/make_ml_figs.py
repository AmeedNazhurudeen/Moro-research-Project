"""
make_ml_figs.py - presentation figures for the learned-tip leaf method, built from the REAL hand labels and results.
Models shown for a scan are trained WITHOUT that scan (leave-one-scan-out), so nothing is in-sample.

  python pipeline/make_ml_figs.py            -> results/leaves/figures/ml/*.png
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageChops
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import real_gt as G
import eval_real_gt as E
import exp_tipml as X
import leaf_learn as LL
import step5_leaf_instances as S5

OUT = R.RESULTS / "leaves" / "figures" / "ml"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "Verdana"
PAL = S5.PALETTE
DK, GRN, RED, GRY = "#1E4D35", "#2F8F5B", "#C0392B", "#5F6F66"


def trim(f, pad=14):
    im = Image.open(f).convert("RGB")
    bb = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if bb:
        im = im.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.size[0]), min(bb[3] + pad, im.size[1])))
    im.save(f)
    print(Path(f).name, im.size, round(im.size[0] / im.size[1], 2))


def loso_model(real, hold):
    tr = [s for s in G.STAGES if s != hold]
    Xr = np.vstack([real[s][0][real[s][1] >= 0] for s in tr])
    yr = np.concatenate([real[s][1][real[s][1] >= 0] for s in tr])
    return LL.fit_model(Xr, yr, None, "rf")


class Recorder:
    def __init__(self, model, thr):
        self.model, self.thr, self.rec = model, thr, None

    def __call__(self, ctx, cands):
        X_ = LL.tip_features(ctx, cands)
        p = self.model.predict_proba(X_)[:, 1]
        self.rec = (ctx, cands, p)
        keep = [c for c, pi in zip(cands, p) if pi >= self.thr]
        return keep or [cands[int(np.argmax(p))]]


def plant_score(lab_all, gt_all, ix):
    m = np.zeros(len(gt_all), bool); m[ix] = True
    return G.score(np.where(m, lab_all, -1), np.where(m, G.clean_gt(gt_all), -1))


def main():
    base = dict(S5.CONFIG, method="D")
    cfgc = dict(base, tip_cand_persist=S5.CONFIG["tip_cand_persist"])
    real = X.collect_real(cfgc)
    picks = [("P2", 1), ("P5", 1)]     # (scan, index into that scan's labelled plants): a young and a mature plant
    # ---- figure 1: hand labels vs fixed D vs learned E, two held-out plants ----
    fig, axes = plt.subplots(2, 3, figsize=(13.3, 8.8), dpi=230)
    info = {}
    figC, axC = plt.subplots(2, 2, figsize=(11.6, 8.4), dpi=230)
    for r, (st, k) in enumerate(picks):
        pts, pred, gt = G.load_scan(st)
        p = E.plants_for(st)[k]
        ix = p["idx"]
        P = pts[ix]
        stem = pred[ix] == R.CLASS_STEM
        g = G.clean_gt(gt)[ix]
        model = loso_model(real, st)
        rec = Recorder(model, S5.CONFIG["tip_thr"])
        resD = S5.segment_plant(P, stem, base)
        resE = S5.segment_plant(P, stem, dict(cfgc, tip_selector=rec))
        full = {}
        for nm, res in (("D", resD), ("E", resE)):
            lab_all = np.full(len(pts), -1); lab_all[ix] = res["lab"]
            full[nm] = plant_score(lab_all, gt, ix)
        info[st] = dict(plant=int(p["plant"]), hand_leaves=int(len(np.unique(g[g >= 0]))),
                        D=dict(leaves=int(resD["lab"].max()) + 1, iou=round(full["D"]["mean_iou"], 3), found=full["D"]["tp"]),
                        E=dict(leaves=int(resE["lab"].max()) + 1, iou=round(full["E"]["mean_iou"], 3), found=full["E"]["tp"]))
        # panels
        ax = axes[r]
        ax[0].scatter(P[:, 0], P[:, 2], s=0.4, c="#DDDDDD", linewidths=0)
        for j, u in enumerate(np.unique(g[g >= 0])):
            m = g == u
            ax[0].scatter(P[m, 0], P[m, 2], s=0.8, c=PAL[j % len(PAL)], linewidths=0)
        ax[0].set_title(f"{'Young' if st == 'P2' else 'Mature'} plant ({st}): hand-labelled leaves ({info[st]['hand_leaves']})", fontsize=10, color=DK, loc="left")
        for a, (nm, res, ttl) in zip(ax[1:], (("D", resD, "Fixed 13 cm threshold"), ("E", resE, "Learned tip verifier"))):
            lab = res["lab"]; st2 = res["stem2"]
            a.scatter(P[:, 0], P[:, 2], s=0.4, c="#DDDDDD", linewidths=0)
            for j in range(int(lab.max()) + 1):
                m = lab == j
                a.scatter(P[m, 0], P[m, 2], s=0.8, c=PAL[j % len(PAL)], linewidths=0)
            a.scatter(P[st2, 0], P[st2, 2], s=0.8, c="#5a3a22", linewidths=0)
            i_ = info[st][nm]
            a.set_title(f"{ttl}: {i_['leaves']} leaves, IoU {i_['iou']:.2f}", fontsize=10, color=(GRN if nm == "E" else GRY), loc="left")
        # ---- figure 2: tip candidates with verifier probability ----
        ctx, cands, pr = rec.rec
        L, D = ctx["L"], ctx["D"]
        fin = np.isfinite(D)
        for c_, (a, ttl) in enumerate(zip(axC[r], ("All distance peaks (candidates)", "After the verifier"))):
            a.scatter(L[fin, 0], L[fin, 2], s=0.5, c=D[fin], cmap="Greys", linewidths=0, vmin=0, vmax=np.nanmax(D[fin]) * 1.2)
            nodes = np.array([c[0] for c in cands])
            for nd, pi in zip(nodes, pr):
                keep = pi >= rec.thr
                if c_ == 1 and not keep:
                    continue
                a.scatter(L[nd, 0], L[nd, 2], s=130 if keep else 60, marker="*" if keep else "x", c=(GRN if keep else RED),
                          edgecolors="white" if keep else None, linewidths=0.7, zorder=5)
                if c_ == 0:
                    a.annotate(f"{pi:.2f}", (L[nd, 0], L[nd, 2]), fontsize=7, color=(GRN if keep else RED), xytext=(3, 3), textcoords="offset points")
            n_keep = int((pr >= rec.thr).sum())
            a.set_title(f"{'Young' if st == 'P2' else 'Mature'} plant: {ttl}" + (f" ({len(cands)})" if c_ == 0 else f" ({n_keep} kept)"), fontsize=9.5, color=DK, loc="left")
            a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values(): sp.set_color("#D7DCE1")
    for a in axes.ravel():
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_color("#D7DCE1")
    fig.suptitle("Same plant, three views: real hand labels, the fixed rule, and the learned verifier (model never saw this scan)", fontsize=11.5, color=DK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "hand_vs_fixed_vs_learned.png", facecolor="white"); plt.close(fig); trim(OUT / "hand_vs_fixed_vs_learned.png")
    figC.suptitle("Verifier probability per distance peak: green star = kept as a leaf tip, red cross = dropped", fontsize=11, color=DK)
    figC.tight_layout(rect=(0, 0, 1, 0.96))
    figC.savefig(OUT / "tip_candidates.png", facecolor="white"); plt.close(figC); trim(OUT / "tip_candidates.png")

    # ---- figure 3: hand-leaf sizes (label artefacts) ----
    fig, ax = plt.subplots(figsize=(11.5, 3.6), dpi=230)
    rows = []
    for st in G.STAGES:
        _, _, gt = G.load_scan(st)
        ids, cnt = np.unique(gt[gt >= 0], return_counts=True)
        rows += [(st, int(i), int(c)) for i, c in zip(ids, cnt)]
    sizes = np.array([r[2] for r in rows])
    order = np.argsort(sizes)
    cols = [(RED if (s < G.MIN_GT_PTS or s > G.MAX_GT_PTS) else GRN) for s in sizes[order]]
    ax.bar(range(len(sizes)), sizes[order], color=cols, width=0.85)
    ax.set_yscale("log")
    ax.axhline(G.MIN_GT_PTS, color=GRY, lw=1, ls="--"); ax.axhline(G.MAX_GT_PTS, color=GRY, lw=1, ls="--")
    ax.text(len(sizes) - 0.5, G.MIN_GT_PTS * 1.15, "300 points", ha="right", fontsize=9, color=GRY)
    ax.text(len(sizes) - 0.5, G.MAX_GT_PTS * 1.15, "6,000 points", ha="right", fontsize=9, color=GRY)
    ax.set_xticks([]); ax.set_ylabel("points in the hand-labelled leaf", fontsize=10)
    ax.set_title(f"{len(sizes)} hand-labelled leaves, sorted by size: green = used for scoring ({int((np.array(cols) == GRN).sum())}), red = label artefacts ({int((np.array(cols) == RED).sum())})", fontsize=10.5, color=DK, loc="left")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "hand_leaf_sizes.png", facecolor="white"); plt.close(fig); trim(OUT / "hand_leaf_sizes.png")
    removed = [(s, i, c) for (s, i, c) in rows if c < G.MIN_GT_PTS or c > G.MAX_GT_PTS]

    # ---- figure 4: Plan E on a whole real scan ----
    SC = "G-DRD03-230629"
    n_valid = len(list(csv.DictReader(open(R.RESULTS / "instances" / SC / "plant_summary.csv"))))
    counts = {}
    for r_ in csv.DictReader(open(R.RESULTS / "leaves" / "E" / SC / "leaf_summary.csv")):
        counts[r_["plant"]] = counts.get(r_["plant"], 0) + 1
    cols_n = 5; rows_n = int(np.ceil(n_valid / cols_n))
    fig, axs = plt.subplots(rows_n, cols_n, figsize=(13.3, 2.55 * rows_n), dpi=220)
    for k, a in enumerate(axs.ravel()):
        if k >= n_valid:
            a.axis("off"); continue
        v = PlyData.read(str(R.RESULTS / "leaves" / "E" / SC / f"plant_{k + 1:02d}_leaves.ply"))["vertex"].data
        Pp = np.column_stack([v["x"], v["y"], v["z"]]); Cc = np.column_stack([v["red"], v["green"], v["blue"]]) / 255.0
        a.scatter(Pp[:, 0], Pp[:, 2], s=0.35, c=Cc, linewidths=0)
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_color("#D7DCE1")
        a.set_title(f"Plant {k + 1}: {counts.get(f'plant_{k + 1:02d}', 0)} leaves", fontsize=10.5, color=DK, pad=3)
    fig.tight_layout(); fig.savefig(OUT / "plan_E_montage_230629.png", facecolor="white"); plt.close(fig); trim(OUT / "plan_E_montage_230629.png")
    json.dump(dict(plants=info, removed_hand_leaves=removed, n_hand_leaves=len(rows)),
              open(R.RESULTS / "reports" / "ml_figure_numbers.json", "w"), indent=1)
    print(json.dumps(info, indent=1)); print("removed:", removed)


if __name__ == "__main__":
    main()

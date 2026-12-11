"""Slide figures for the leaf + model work -> results/leaves/figures/"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rfpipe as R
import step5_leaf_instances as S5
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = R.RESULTS / "leaves" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
cloud = "G-DRD03-230629.ply"
plants = {nm: (p, s) for nm, p, s in S5.load_cloud_plants(cloud, S5.CONFIG)}

# 1) Plan B vs Plan A on the same plants
pick = ["plant_02", "plant_07", "plant_12", "plant_18"]
fig, ax = plt.subplots(2, 4, figsize=(14, 7.2))
for j, nm in enumerate(pick):
    pts, stem = plants[nm]
    for i, m in enumerate("BA"):
        res = S5.segment_plant(pts, stem, dict(S5.CONFIG, method=m))
        S5.draw([ax[i, j]], pts, stem, res["lab"], 1, 2)
        ax[i, j].set_title(f"{'Plan B (components)' if m=='B' else 'Plan A (stem-anchored)'}  "
                           f"{nm}: {int(res['lab'].max())+1} leaves", fontsize=9)
fig.suptitle("Leaf instances, same plants: baseline vs stem-anchored geodesic growing (no ground truth yet)")
fig.tight_layout(); fig.savefig(OUT / "fig1_planB_vs_planA.png", dpi=130); plt.close(fig)

# 2) full-row montages (copies of the step-5 outputs, A)
import shutil
for c in ("G-DRD02-230621", "G-DRD03-230629"):
    src = R.RESULTS / "leaves" / "A" / c / "_montage.png"
    if src.exists():
        shutil.copy(src, OUT / f"fig2_montage_A_{c}.png")

# 3) random forest before / after (LOSO only)
log = pd.read_csv(R.RESULTS / "reports" / "tuning_log.csv")
rows = {"baseline\nExtraTrees": "B_baseline_et_reproduce", "+ column\nfeatures": "B_et_plus_column_feats",
        "RF instead\nof ET": "B_rf_colfeats", "+ 2 smoothing\nrounds": "B_rf_colfeats_smooth_k96_r2",
        "+ stem blob\ncleanup": "B_rf_colfeats_r2_stemcleanup150"}
d = log.set_index("experiment").loc[list(rows.values())]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
x = np.arange(len(d)); w = 0.38
ax.bar(x - w/2, d.loso_stem_iou, w, label="stem IoU", color="#964B28")
ax.bar(x + w/2, d.loso_miou, w, label="mIoU", color="#2C5F2D")
for i, (a, b) in enumerate(zip(d.loso_stem_iou, d.loso_miou)):
    ax.text(i - w/2, a + .01, f"{a:.3f}", ha="center", fontsize=8); ax.text(i + w/2, b + .01, f"{b:.3f}", ha="center", fontsize=8)
ax.set_xticks(x, list(rows)); ax.set_ylim(0.5, 0.9); ax.legend()
ax.set_title("Leave-one-stage-out only (the honest metric)")
fig.tight_layout(); fig.savefig(OUT / "fig3_rf_before_after.png", dpi=130); plt.close(fig)

# 4) leaf attempts
ll = pd.read_csv(R.RESULTS / "reports" / "leaf_log.csv")
ll = ll[(ll.split == "tune") & ll.tag.str.match(r"^(B_baseline|A\d\d_)") & ~ll.tag.str.contains("rewrite")]
fig, ax = plt.subplots(figsize=(10, 4))
cols = ["#888" if m == "B" else "#2C5F2D" for m in ll.method]
ax.bar(range(len(ll)), ll.proxy_score, color=cols)
ax.set_xticks(range(len(ll)), ll.tag, rotation=60, ha="right", fontsize=8)
ax.set_ylim(0.5, 0.85); ax.set_ylabel("proxy score (NOT accuracy)")
ax.set_title("Leaf-segmentation attempts on the tuning plants (grey = Plan B baseline)")
fig.tight_layout(); fig.savefig(OUT / "fig4_leaf_attempts_proxy.png", dpi=130); plt.close(fig)
print("saved", sorted(p.name for p in OUT.iterdir()))

"""
viz_leaves.py - big multi-view renders of a leaf segmentation, for checking by eye.

A single side view hides a lot (leaves that overlap in projection look merged).
This draws front, side and top views, optionally two labelings next to each other.
"""
import sys
from pathlib import Path

import numpy as np

PALETTE = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#42D4F4",
           "#F032E6", "#BFEF45", "#FABED4", "#469990", "#DCBEFF", "#9A6324",
           "#800000", "#AAFFC3", "#808000", "#000075", "#00A5A5", "#B03060",
           "#FFD700", "#00FF7F"]
STEM_COL, GREY = "#5a3a22", "#BBBBBB"


def _draw(ax, P, stem, lab, hv, s=1.2):
    h, v = hv
    ax.scatter(P[stem, h], P[stem, v], s=s, c=STEM_COL, linewidths=0)
    um = (~stem) & (lab < 0)
    if um.any():
        ax.scatter(P[um, h], P[um, v], s=s, c=GREY, linewidths=0)
    for l in range(int(lab.max()) + 1 if lab.size else 0):
        m = (lab == l) & ~stem
        if m.any():
            ax.scatter(P[m, h], P[m, v], s=s, c=PALETTE[l % len(PALETTE)], linewidths=0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def multiview(entries, path, title="", views=((0, 2), (1, 2), (0, 1))):
    """entries: list of (name, pts, stem_mask, labels). One row per entry."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nr, nc = len(entries), len(views)
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 5.0 * nr), squeeze=False)
    for r, (nm, P, stem, lab) in enumerate(entries):
        for c, hv in enumerate(views):
            _draw(axes[r, c], P, stem, lab, hv)
        axes[r, 0].set_title(f"{nm}   {int(lab.max()) + 1} leaves", fontsize=11, loc="left")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=85); plt.close(fig)

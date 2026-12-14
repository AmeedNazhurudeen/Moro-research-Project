"""
Single-leaf growth tracking across scan dates.

Picks ONE leaf of a plant on the first scan date and follows that same leaf
through every later scan date, then writes (all inside leaf_output/Plant_LR_<id>/):

  01_leaf_per_date/leaf_<date>.png   one 3D image per date, only the tracked leaf
  02_leaf_growth_series.png          all dates side by side (same style as the
                                     plant growth overlay: current date blue,
                                     earlier dates grey, axes in m)
  03_leaf_growth_graph.png           leaf length over time + growth per interval
  04_leaf_all_dates_overlay.png      the leaf from every date in one 3D view
  (every scan date has its own fixed colour in all images)
  leaf_growth.csv                    per-date measurements of the tracked leaf
  pipeline/<date>/                   pipeline outputs for this run (scratch)

It reuses the functions of ../final_final_changes.py without modifying that file
or anything inside growth_analysis/.

Usage:
    .venv/bin/python leaf_output/leaf_growth.py                 # Plant 1, longest leaf on day 1
    .venv/bin/python leaf_output/leaf_growth.py --plant_id 3 --leaf 2
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import final_final_changes as ffc  # noqa: E402

CURRENT = ffc._OVERLAY_CURRENT_COLOR
PREVIOUS = ffc._OVERLAY_PREVIOUS_COLOR
SURFACE = ffc._CHART_SURFACE
INK = ffc._INK_PRIMARY
INK2 = ffc._INK_SECONDARY
MUTED = ffc._INK_MUTED

# One fixed colour per scan date, in date order (Okabe-Ito, colour-blind safe).
DATE_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def date_colors(dates: list[str]) -> dict[str, str]:
    return {d: DATE_PALETTE[i % len(DATE_PALETTE)] for i, d in enumerate(sorted(dates))}


@dataclass
class LeafObs:
    leaf_no: int            # leaf number as in that date's leaf_measurements.csv (1-based)
    points: np.ndarray      # leaf cluster points, aligned (stem base at origin)
    junction: np.ndarray    # stem-leaf attachment point, aligned
    insertion_h: float      # junction height above stem base (m)
    azimuth: float          # horizontal direction stem -> leaf (deg)
    length: float           # geodesic midrib length (m)
    angle: float            # junction->tip angle from vertical (deg)


# -----------------------------------------------------------------------------
# 1. Run the original pipeline per date and collect individual leaves
# -----------------------------------------------------------------------------


def _stem_base(stem_pts: np.ndarray, all_pts: np.ndarray) -> np.ndarray:
    """Same rule as final_final_changes._align_to_stem_base."""
    if len(stem_pts):
        z0 = float(stem_pts[:, 2].min())
        low = stem_pts[stem_pts[:, 2] <= z0 + 0.01]
        return np.array([*low[:, :2].mean(axis=0), z0])
    return np.array([0.0, 0.0, float(all_pts[:, 2].min())])


def leaves_for_stage(plant_id: int, stage_date: str, plant_dir: Path, work_dir: Path) -> list[LeafObs]:
    cfg = replace(ffc.PipelineConfig(), output_dir=work_dir)
    las = ROOT / "growth_analysis" / f"Plant_LR_{plant_id}" / stage_date / "_geometry_cache.las"
    if not las.is_file():  # fall back to loading the raw stage file
        xyz = ffc.load_stage_plant_xyz(plant_dir, plant_id)
        las = work_dir / "_geometry_cache.las"
        ffc._write_xyz_las(las, xyz)
    res = ffc.run_pipeline(las, cfg, show_o3d_steps=False, show_pyvista=False)

    base = _stem_base(res.segmentation.stem_points, res.preprocess.xyz_work)
    stem_line = res.smoothed_stem - base if len(res.smoothed_stem) else np.zeros((1, 3))
    sk = res.leaf_skeleton
    out: list[LeafObs] = []
    for k, (ci, path) in enumerate(zip(sk.cluster_indices, sk.paths)):
        pts = res.leaf_clusters.clusters[ci] - base
        j = sk.junctions[k] - base
        s = stem_line[np.argmin(np.abs(stem_line[:, 2] - j[2]))]
        d = pts[:, :2].mean(axis=0) - s[:2]
        out.append(
            LeafObs(
                leaf_no=k + 1,
                points=pts,
                junction=j,
                insertion_h=float(j[2]),
                azimuth=math.degrees(math.atan2(d[1], d[0])),
                length=ffc._path_length(path),
                angle=ffc._leaf_angle_deg(sk.junctions[k], sk.tips[k]),
            )
        )
    return out


# -----------------------------------------------------------------------------
# 2. Track the chosen leaf from date to date
# -----------------------------------------------------------------------------


def _ang_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def match_cost(prev: LeafObs, cur: LeafObs) -> float:
    """Low cost = same leaf. A leaf keeps its attachment height and direction
    around the stem, and does not shrink much."""
    c = abs(cur.insertion_h - prev.insertion_h) / 0.06
    c += _ang_diff(cur.azimuth, prev.azimuth) / 60.0
    if cur.length < 0.6 * prev.length:
        c += (prev.length - cur.length) / max(prev.length, 1e-6) * 2.0
    return c


def track_leaf(stages: dict[str, list[LeafObs]], start_leaf: int, max_cost: float) -> dict[str, LeafObs | None]:
    dates = sorted(stages)
    track: dict[str, LeafObs | None] = {dates[0]: stages[dates[0]][start_leaf - 1]}
    last = track[dates[0]]
    for d in dates[1:]:
        cands = stages[d]
        if not cands:
            track[d] = None
            continue
        costs = [match_cost(last, c) for c in cands]
        best = int(np.argmin(costs))
        if costs[best] <= max_cost:
            track[d] = cands[best]
            last = cands[best]
        else:
            track[d] = None  # leaf not found (fallen / not detected)
        print(f"    {d}: best match leaf {cands[best].leaf_no} (cost {costs[best]:.2f})"
              + ("" if track[d] else "  -> not detected"))
    return track


# -----------------------------------------------------------------------------
# 3. Outputs
# -----------------------------------------------------------------------------


def _bounds(track: dict[str, LeafObs | None]) -> tuple[np.ndarray, np.ndarray]:
    pts = np.vstack([o.points for o in track.values() if o is not None])
    pad = 0.02
    mins, maxs = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    mins[2] = min(0.0, mins[2])
    return mins, maxs


def _draw_leaf_panel(ax, cur: LeafObs | None, earlier: list[tuple[LeafObs, str]], mins, maxs,
                     title: str, color: str = CURRENT) -> None:
    rng = np.random.default_rng(0)

    def sub(p: np.ndarray, n: int = 3000) -> np.ndarray:
        return p[rng.choice(len(p), n, replace=False)] if len(p) > n else p

    ax.set_facecolor(SURFACE)
    for e, ec in earlier:
        p = sub(e.points)
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=2, c=ec, alpha=0.3, linewidths=0, depthshade=False)
    if cur is not None:
        p = sub(cur.points)
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=3, c=color, alpha=0.8, linewidths=0, depthshade=False)
    else:
        ax.text2D(0.5, 0.5, "leaf not detected", transform=ax.transAxes, ha="center",
                  va="center", color=MUTED, fontsize=10)
    ax.set_xlim(mins[0], maxs[0])
    ax.set_ylim(mins[1], maxs[1])
    ax.set_zlim(mins[2], maxs[2])
    ax.set_box_aspect(tuple(maxs - mins))
    ax.view_init(elev=18, azim=-60)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=6)
    ax.set_title(title, color=INK, fontsize=10)


def _len_text(o: LeafObs | None) -> str:
    return "not detected" if o is None else f"length {o.length * 100:.1f} cm"


def save_per_date_images(plant_id: int, track, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mins, maxs = _bounds(track)
    colors = date_colors(list(track))
    for d, o in track.items():
        fig = plt.figure(figsize=(5.2, 5.4))
        fig.patch.set_facecolor(SURFACE)
        ax = fig.add_subplot(111, projection="3d")
        _draw_leaf_panel(ax, o, [], mins, maxs, f"{d}  —  {_len_text(o)}", color=colors[d])
        fig.suptitle(f"Plant_LR_{plant_id} — tracked leaf  (axes in m, from stem base)",
                     color=INK, fontsize=10, x=0.03, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out_dir / f"leaf_{d}.png", dpi=160, facecolor=SURFACE)
        plt.close(fig)


def save_growth_series(plant_id: int, track, out_path: Path) -> None:
    dates = sorted(track)
    mins, maxs = _bounds(track)
    colors = date_colors(dates)
    n = len(dates)
    fig = plt.figure(figsize=(3.3 * n, 5.4))
    fig.patch.set_facecolor(SURFACE)
    for i, d in enumerate(dates):
        ax = fig.add_subplot(1, n, i + 1, projection="3d")
        earlier = [(track[p], colors[p]) for p in dates[:i] if track[p] is not None]
        _draw_leaf_panel(ax, track[d], earlier, mins, maxs, d, color=colors[d])
        ax.title.set_color(colors[d])
        ax.title.set_fontweight("bold")

    lines = ["Leaf length (growth)"]
    prev: tuple[str, LeafObs] | None = None
    for d in dates:
        o = track[d]
        if o is None:
            lines.append(f"{d}   not detected")
            continue
        if prev is None:
            lines.append(f"{d}  {o.length * 100:5.1f} cm")
        else:
            g = (o.length - prev[1].length) * 100
            days = (date.fromisoformat(d) - date.fromisoformat(prev[0])).days
            lines.append(f"{d}  {o.length * 100:5.1f} cm ({'+' if g >= 0 else '-'}{abs(g):.1f} cm / {days}d)")
        prev = (d, o)

    handles = [plt.Line2D([], [], marker="o", linestyle="", color=colors[d], label=d) for d in dates]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8, labelcolor=INK2,
               ncol=len(dates), title="scan date (earlier dates shown faded)", title_fontsize=8)
    fig.suptitle(f"Plant_LR_{plant_id} — single leaf growth across scan dates  "
                 "(axes in m, height measured from stem base)",
                 color=INK, fontsize=13, x=0.02, ha="left")
    fig.text(0.02, 0.02, "\n".join(lines), fontsize=7.5, family="monospace", color=INK,
             va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor="#cbd0bc", alpha=0.92))
    fig.tight_layout(rect=(0, 0.2, 1, 0.92))
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def save_all_dates_overlay(plant_id: int, track, out_path: Path) -> None:
    """One 3D view with the tracked leaf from every date, each in its date colour."""
    dates = sorted(track)
    colors = date_colors(dates)
    mins, maxs = _bounds(track)
    fig = plt.figure(figsize=(7, 6.4))
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_subplot(111, projection="3d")
    rng = np.random.default_rng(0)
    handles = []
    for d in dates:
        o = track[d]
        label = f"{d}  ({_len_text(o)})"
        if o is not None:
            p = o.points if len(o.points) <= 3000 else o.points[rng.choice(len(o.points), 3000, replace=False)]
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=3, c=colors[d], alpha=0.75, linewidths=0, depthshade=False)
        handles.append(plt.Line2D([], [], marker="o", linestyle="", color=colors[d], label=label))
    _draw_leaf_panel(ax, None, [], mins, maxs, "")
    for t in ax.texts:  # remove the "not detected" placeholder used by the panel helper
        t.remove()
    fig.legend(handles=handles, loc="lower left", frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle(f"Plant_LR_{plant_id} — tracked leaf, all scan dates  (axes in m, from stem base)",
                 color=INK, fontsize=11, x=0.03, ha="left")
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cbd0bc")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#e6e6e0", linewidth=0.8)
    ax.set_axisbelow(True)


def save_growth_graph(plant_id: int, track, out_path: Path) -> None:
    dates = sorted(track)
    d0 = date.fromisoformat(dates[0])
    found = [(d, o) for d, o in track.items() if o is not None]
    days = [(date.fromisoformat(d) - d0).days for d, _ in found]
    lengths = [o.length * 100 for _, o in found]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.patch.set_facecolor(SURFACE)

    colors = date_colors(dates)

    # Left: leaf length over time (line neutral, one coloured point per date)
    _style(a1)
    a1.plot(days, lengths, color=PREVIOUS, linewidth=2, zorder=1)
    a1.scatter(days, lengths, s=90, c=[colors[d] for d, _ in found], edgecolors=SURFACE,
               linewidths=2, zorder=2)
    for x, y in zip(days, lengths):
        a1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color=INK2)
    for d in dates:
        if track[d] is None:
            x = (date.fromisoformat(d) - d0).days
            a1.axvline(x, color=PREVIOUS, linestyle="--", linewidth=1)
            a1.text(x, 0, " not detected", rotation=90, fontsize=7, color=MUTED, va="bottom")
    a1.set_xticks([(date.fromisoformat(d) - d0).days for d in dates], dates, rotation=0)
    a1.set_ylim(0, max(lengths) * 1.2 if lengths else 1)
    a1.set_ylabel("leaf length (cm)", color=INK2, fontsize=9)
    a1.set_title("Leaf length over time", color=INK, fontsize=11, loc="left")

    # Right: growth rate per interval (between consecutive detections)
    _style(a2)
    labels, rates, bar_cols = [], [], []
    for (da, oa), (db, ob) in zip(found, found[1:]):
        n = (date.fromisoformat(db) - date.fromisoformat(da)).days
        labels.append(f"{da[5:]}→{db[5:]}")
        rates.append((ob.length - oa.length) * 100 / max(n, 1))
        bar_cols.append(colors[db])  # bar takes the colour of the date it grows into
    a2.bar(labels, rates, color=bar_cols, width=0.6)
    a2.axhline(0, color="#cbd0bc", linewidth=1)
    lo = min([0.0, *rates])
    a2.set_ylim(lo * 1.35 if lo < 0 else 0, max([0.0, *rates]) * 1.15 + 0.05)
    for i, r in enumerate(rates):
        a2.annotate(f"{r:+.2f}", (i, r), textcoords="offset points",
                    xytext=(0, 4 if r >= 0 else -12), ha="center", fontsize=8, color=INK2)
    a2.set_ylabel("growth rate (cm / day)", color=INK2, fontsize=9)
    a2.set_title("Growth rate per interval", color=INK, fontsize=11, loc="left")
    a2.tick_params(axis="x", labelsize=8)

    if len(found) >= 2:
        total = lengths[-1] - lengths[0]
        span = days[-1] - days[0]
        stats = (f"start {lengths[0]:.1f} cm   end {lengths[-1]:.1f} cm   "
                 f"total {total:+.1f} cm in {span} d   mean {total / max(span, 1):+.2f} cm/day   "
                 f"detected on {len(found)}/{len(dates)} dates")
        fig.text(0.02, 0.02, stats, fontsize=8.5, color=INK2)

    fig.legend(handles=[plt.Line2D([], [], marker="o", linestyle="", color=colors[d], label=d)
                        for d in dates],
               loc="upper right", frameon=False, fontsize=8, labelcolor=INK2, ncol=len(dates))
    fig.suptitle(f"Plant_LR_{plant_id} — tracked leaf growth analysis", color=INK,
                 fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def save_csv(plant_id: int, track, path: Path) -> None:
    dates = sorted(track)
    d0 = date.fromisoformat(dates[0])
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["plant_id", "stage_date", "days_from_first", "status", "leaf_no_in_that_date",
                    "leaf_length_m", "insertion_height_above_base_m", "leaf_angle_deg",
                    "azimuth_deg", "n_points"])
        for d in dates:
            o = track[d]
            dd = (date.fromisoformat(d) - d0).days
            if o is None:
                w.writerow([f"Plant_LR_{plant_id}", d, dd, "not_detected", "", "", "", "", "", ""])
            else:
                w.writerow([f"Plant_LR_{plant_id}", d, dd, "detected", o.leaf_no, f"{o.length:.6f}",
                            f"{o.insertion_h:.6f}", f"{o.angle:.2f}", f"{o.azimuth:.1f}", len(o.points)])


# -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plant_id", type=int, default=1)
    ap.add_argument("--leaf", type=int, default=None,
                    help="Leaf number on the first date (default: the longest leaf)")
    ap.add_argument("--max_cost", type=float, default=3.0,
                    help="Above this match cost the leaf is marked 'not detected'")
    args = ap.parse_args()

    plant_out = HERE / f"Plant_LR_{args.plant_id}"
    stages = ffc.discover_growth_stages(ROOT)
    leaves: dict[str, list[LeafObs]] = {}
    for _label, stage_date, plant_dir in stages:
        print(f"=== Plant_LR_{args.plant_id} @ {stage_date}")
        leaves[stage_date] = leaves_for_stage(args.plant_id, stage_date, plant_dir,
                                              plant_out / "pipeline" / stage_date)

    first = sorted(leaves)[0]
    if not leaves[first]:
        raise SystemExit(f"No leaves detected on the first date {first}.")
    start = args.leaf or (int(np.argmax([o.length for o in leaves[first]])) + 1)
    print(f"[Leaf] Tracking leaf {start} of {first}")
    track = track_leaf(leaves, start, args.max_cost)

    save_per_date_images(args.plant_id, track, plant_out / "01_leaf_per_date")
    save_growth_series(args.plant_id, track, plant_out / "02_leaf_growth_series.png")
    save_growth_graph(args.plant_id, track, plant_out / "03_leaf_growth_graph.png")
    save_all_dates_overlay(args.plant_id, track, plant_out / "04_leaf_all_dates_overlay.png")
    save_csv(args.plant_id, track, plant_out / "leaf_growth.csv")
    print(f"[Leaf] Outputs written to {plant_out}")


if __name__ == "__main__":
    main()

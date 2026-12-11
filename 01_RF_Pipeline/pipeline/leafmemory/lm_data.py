"""M1: load scans (points, class), stem seeds, plant bases. float64 with a fixed origin."""
import sys, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rfpipe as R
import real_gt as G
import step4_plant_instances as S4

OUT = R.RESULTS / "leafmemory"; CACHE = OUT / "_cache"; CACHE.mkdir(parents=True, exist_ok=True)
SCANS = ["P2", "P3", "P4", "P5"]
DATES = {"P1": "2023-06-01", "P2": "2023-06-21", "P3": "2023-06-29", "P4": "2023-07-05", "P5": "2023-07-11"}
DAYS = {"P2": 20, "P3": 28, "P4": 34, "P5": 40}   # days since P1
ORIGIN = None


def load(st):
    """pts (float64, origin-shifted), cls (1 stem,0 leaf,-1 unsure -> R classes), gt hand ids (clean), seeds"""
    f = CACHE / f"scan_{st}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    pts, pred, gt = G.load_scan(st)
    pts = np.asarray(pts, np.float64)
    grow = np.where(pred == R.CLASS_UNKNOWN, R.CLASS_LEAF, pred)
    seeds = S4.find_seeds(pts, grow)
    d = dict(pts=pts, cls=pred, gt=gt, seeds=seeds)
    pickle.dump(d, open(f, "wb"))
    return d


def origin():
    d = load("P3")
    return d["pts"].mean(axis=0)


def seed_bases(d):
    """xy base of every stem cluster = median xy of its lowest 25% points."""
    out = []
    for s in d["seeds"]:
        p = d["pts"][s]
        lo = p[:, 2] <= np.quantile(p[:, 2], 0.25)
        out.append(np.r_[np.median(p[lo, :2], axis=0), p[:, 2].min(), p[:, 2].max()])
    return np.array(out)

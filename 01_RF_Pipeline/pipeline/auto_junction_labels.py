"""Auto-label the stem/leaf junction of EVERY plant in P4 and P5 (the July scans) with the same
centre-line rule as make_junction_labels.py (stem <=2.5 cm, leaf 4-12 cm). Writes data/4_labels_extra_AUTO."""
import sys, numpy as np
from pathlib import Path
from plyfile import PlyData, PlyElement
from sklearn.cluster import DBSCAN
import rfpipe as R, make_junction_labels as M
OUT = R.ROOT/"data"/"4_labels_extra_AUTO"; OUT.mkdir(exist_ok=True)
BK = R.RESULTS/"_backup_before_junction_labels"/"predictions"
def pred_of(p):
    d = PlyData.read(str(p))["vertex"].data
    return np.where(d["red"]==150,0,np.where(d["red"]==60,1,2)), d["red"]==0
for st in ["P4","P5"]:
    f = R.GDIR/R.STAGES[st]; pts = R.cached_points(f); z0 = pts[:,2].min()
    new,uns = pred_of(R.RESULTS/"predictions"/f"{f.stem}__pred.ply")
    old,_ = pred_of(BK/f"{f.stem}__pred.ply")
    pred = np.where((new==0)|(old==0)|uns, 0, 1)          # candidate stem = any model says stem/unsure
    ci = np.where(pred==0)[0]
    lb = DBSCAN(eps=0.05, min_samples=15).fit_predict(pts[ci,:2])
    stem_set, leaf_set = [], []
    n_ok = 0
    for k in set(lb)-{-1}:
        q = ci[lb==k]
        if len(q) < 150: continue
        Z = pts[q,2]-z0
        low = q[Z < Z.min()+0.10]
        cx, cy = np.median(pts[low,:2],axis=0); zt = float(Z.max())
        a = M.fit_axis(pts, pred, z0, cx, cy, zt)
        if a is None or a[2] < 0.6: continue
        zs, cs, cov = a
        if np.linalg.norm(cs[-1]-cs[0]) > 0.12: continue   # leaning / mis-fitted
        site = dict(cx=cx,cy=cy,z_top=zt,axis_z=zs,axis_xy=cs)
        idx, lab = M.label_from_axis(pts, z0, site)
        stem_set.append(idx[lab==0]); leaf_set.append(idx[lab==1]); n_ok += 1
    S = np.unique(np.concatenate(stem_set)); L = np.setdiff1d(np.unique(np.concatenate(leaf_set)), S)
    for nm, ix in (("stem",S),("leaf",L)):
        v = np.zeros(len(ix), dtype=[("x","f8"),("y","f8"),("z","f8")]); v["x"],v["y"],v["z"] = pts[ix].T
        PlyData([PlyElement.describe(v,"vertex")]).write(str(OUT/f"{st}-{nm}.ply"))
    print(st, "plants labelled", n_ok, "stem", len(S), "leaf", len(L))

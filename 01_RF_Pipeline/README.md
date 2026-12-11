# Stem / Leaf Segmentation of Maize Point Clouds

**Task 1.2 — plant structure segmentation, PhenoRob RP-02**

Given a 3D laser scan of a maize crop row, this pipeline labels every point as
**stem** or **leaf**, then separates the row into **individual plants**.

---

## 1. Results at a glance

| Metric | Random hold-out | Leave-one-stage-out |
|---|---|---|
| Accuracy | **0.9773** | **0.9458** |
| Stem IoU | **0.865** | **0.704** |
| Leaf IoU | **0.973** | see `per_stage_scores.csv` |
| mIoU | **0.919** | **0.820** |

Model: **RandomForest on 46 features** (42 multi-scale shape + 4 column features),
smoothing k=96 x 2 rounds, stem-blob clean-up (<150 pts). Trained on 151,152
hand-labelled points across 5 growth stages.

> **Before the Task-B improvement** (kept in `results/model/et_model_BACKUP_before_taskB.joblib`
> and `results/_backup_before_taskB/`): ExtraTrees, 42 features. Leave-one-stage-out
> stem IoU **0.626**, mIoU **0.768**; random hold-out mIoU 0.855.
> **After:** stem IoU **0.704**, mIoU **0.820** (leave-one-stage-out). The random-split
> jump (0.855 -> 0.919) is the optimistic number and must not be quoted as the gain.

**Which number should you quote?** Both, and say which is which.

- **Random hold-out** hides 30% of labelled points and tests on them. It is the
  standard number and comparable with other work, but it is *optimistic*: a
  held-out point usually sits a few millimetres from a training point on the
  same leaf, so the model has effectively already seen it.
- **Leave-one-stage-out** trains on four growth stages and tests on the fifth,
  which the model has never seen. This is the harder, honest number, and it is
  what "will this work on next season's scan?" actually looks like.

Being upfront about that gap is a strength in a presentation, not a weakness.

**Plant instances:** 15 plants isolated from 230621, 19 from 230629 (21 before the model change; the two that disappeared were debris fragments - see section 11).
**Leaf instances (step 5):** Plan D (section 10b) is the best method; sections 10 and 11 describe the earlier plans.

---

## 2. Folder layout

```
Random forest 2/
├── README.md                   ← this file
├── LABELLING_GUIDE.md          ← how to label more data in CloudCompare
│
├── pipeline/                   ← ALL the code (5 files)
│   ├── rfpipe.py                 shared library: paths, features, IO, metrics
│   ├── step1_downsample.py       raw las  → downsampled ply
│   ├── step2_remove_ground.py    remove soil (CSF+DTM+kNN+HAG)
│   ├── step3_train_predict.py    train classifier, label every cloud
│   ├── step4_plant_instances.py  split the row into individual plants
│   ├── step5_leaf_instances.py   split each plant into leaves (Plans A, B, C, D; D is default)
│   ├── leaf_tracer.py            Plan D: tip persistence + midrib tracing + random walker
│   ├── synth_maize.py            synthetic maize with exact leaf ids (benchmark)
│   ├── bench_synth.py            score a method on the synthetic plants
│   ├── real_checks.py            unsupervised sanity checks on the real plants
│   ├── compare_methods.py        A/B/C/D head-to-head -> reports/leaf_method_comparison.csv
│   ├── viz_leaves.py             multi-view renders for checking by eye
│   ├── eval_leaves.py            leaf metrics (real GT if present, else proxy) + leaf_log.csv
│   ├── make_slide_figures.py     slide figures -> results/leaves/figures/
│   └── tuning/                   the search that chose the settings
│       ├── 10_tune.py              ~30 model configurations
│       ├── 11_tune_smoothing.py    smoothing sweep
│       └── 12_loso_experiments.py  Task B: LOSO-only model improvement log
│
├── data/
│   ├── 1_raw_las/              5 raw scans, 22–37 M points each
│   ├── 2_downsampled/          DRD01..DRD05, 4 mm spacing
│   ├── 3_ground_removed/       G-DRD01..G-DRD05, plant points only
│   └── 4_labels/               P1..P5 stem/leaf hand labels
│
├── results/
│   ├── model/et_model.joblib   the trained classifier
│   ├── predictions/            G-*__pred.ply  ← open these in CloudCompare
│   ├── instances/              one folder per cloud, one .ply per plant
│   ├── figures/                confusion matrix, feature importance, overviews
│   ├── reports/                train_report.txt, metrics.csv, tuning logs
│   └── _feature_cache/         computed geometry (safe to delete, will rebuild)
│
└── _ARCHIVE_delete_me/         ← 6.2 GB of superseded work. DELETE THIS.
```

### Colour code in every output `.ply`

| Colour | Meaning |
|---|---|
| **brown** (150,75,40) | stem |
| **green** (60,150,45) | leaf |
| **purple** (128,0,128) | ground (only in the ground-removal step) |
| **black** (0,0,0) | unknown — the model was not confident enough to commit |

---

## 3. How to run it

```bash
cd "Random forest 2"
python pipeline/step1_downsample.py       # ~5 min, only needed once
python pipeline/step2_remove_ground.py    # ~4 min, only needed once
python pipeline/step3_train_predict.py    # ~2 min
python pipeline/step4_plant_instances.py  # ~2 min
python pipeline/step5_leaf_instances.py   # ~15 s   (--method B for the baseline)
python pipeline/eval_leaves.py --tag mytry --method A [--set key=value] [--final]
```

Every step **skips work that is already done** and checks that an existing
output file is *complete* (header count matches body rows) before skipping it,
so an interrupted run can just be re-run.

Steps 1–2 are already done — the data is in the repo. To retrain after adding
labels, you only need step 3 (and step 4 if you want new instances).

---

## 4. The four steps explained

### Step 1 — Downsample

Raw scans are 22–37 million points: far too heavy to open in CloudCompare for
labelling, and too heavy to compute geometry on.

**Voxel downsampling** divides space into 4 mm cubes and keeps only the first
point in each. The survivors are evenly spaced rather than clumped wherever the
scanner happened to dwell. Result: ~20–70× fewer points.

The files are too large to load at once, so the `.las` is streamed in
4-million-point chunks. Voxel identities are packed into a single `int64` key
rather than Python tuples, which is what keeps the de-duplication fast.

### Step 2 — Remove the ground (CSF → DTM → kNN → HAG)

This is the same method the soil-segmentation team used, running the **real
`cloth-simulation-filter` library**, not an approximation.

1. **CSF (Cloth Simulation Filter)** — the cloud is flipped upside down and a
   stiff virtual cloth is dropped onto it. Being rigid, the cloth drapes over
   the terrain and *bridges across* plants instead of sagging between them.
   Points near where it settles are ground.
2. **DTM (Digital Terrain Model)** — those ground points are gridded into 10 cm
   cells, each keeping the **median** height (median not mean, so one stray low
   point cannot drag a cell down).
3. **kNN gap filling** — cells the cloth never reached (hidden under canopy)
   borrow an inverse-distance weighted height from the nearest filled cells.
4. **HAG (Height Above Ground)** — `hag = z − DTM(x,y)`; anything below 3 cm is
   soil and is dropped.

**Why this step matters so much.** Soil and stem bases are both low, compact and
roughly vertical, so while soil is in the cloud it competes directly with the
stem class. Removing it first raised stem IoU from **0.76 → 0.86**.

> **Why not just threshold the `height` field already in the `.las`?**
> On this data that field behaves as if it came from a near-flat terrain model —
> on DRD05 it correlates with raw `z` at exactly 1.00, i.e. it is `z` minus a
> constant. The field is tilled and uneven, so soil clods sit up to ~17 cm above
> that flat reference and survive a 2–3 cm cut. Rebuilding the DTM locally at
> 10 cm follows the real ground surface and removes them.

Removal rate falls across the season (99.3% → 41.4%) exactly as a canopy fills in.

### Step 3 — Classify stem vs leaf

**a) Features.** A point's raw `(x,y,z)` says nothing about whether it is stem or
leaf — what matters is the *shape of its neighbourhood*. For each point we take
its `k` nearest neighbours and build a 3×3 covariance matrix of that little
cloud. Its three eigenvalues λ₁≥λ₂≥λ₃ describe the local shape:

- one large eigenvalue → a **line** → stem
- two large, one small → a **flat sheet** → leaf
- three similar → a **blob**

From those we compute 14 numbers per point: `linearity`, `planarity`,
`sphericity`, `curvature`, `verticality`, `anisotropy`, `eigenentropy`,
`omnivariance`, `sum_eigen`, `z_range`, `z_std`, `hag`, `radial`, `density`.

**b) Multi-scale.** The same 14 features are computed at **three neighbourhood
sizes: k = 20, 50, 100** (roughly 2 cm, 3 cm, 5 cm), giving **42 features**. The
small scale resolves the fine boundary where a leaf sheath wraps the stalk; the
large scale stays stable where points are sparse. The model picks whichever is
informative per point.

**c) The classifier — ExtraTrees.** Both Random Forest and ExtraTrees build many
decision trees and let them vote. The difference: a Random Forest searches for
the *best* threshold at each split; **ExtraTrees picks thresholds at random** and
keeps the best of those. That extra randomness acts as a regulariser — it fits
the training data slightly worse and *unseen growth stages slightly better*,
which is exactly the trade we want. It is also ~5× faster to train.

**d) Smoothing — the single biggest gain.** The classifier judges each point
alone, blind to its neighbours, so its raw output contains physically impossible
points: a lone stem point in the middle of a leaf blade. We average the class
*probabilities* over each point's 96 nearest neighbours. Speckle disappears;
real boundaries survive, because at a true boundary the neighbourhood genuinely
*is* mixed.

Averaging probabilities (**soft**) beat voting on hard labels at every `k`
tested — an uncertain point contributes proportionally instead of casting a full
vote.

**e) Confidence threshold.** Where the smoothed probability stays below 0.55 the
point is written **black (unknown)** rather than forced into a class. Those
regions are informative: they cluster on merged leaves and occluded stems.

### Step 4 — Individual plants (stem-seeded geodesic growing)

Step 3 says stem-or-leaf but not *which plant*. This step separates them.

1. **Seeds from stems.** Every maize plant has exactly one stalk, and step 3
   already found the stem points, so clustering them (DBSCAN, ε = 5 cm) gives one
   seed per plant. This is more reliable than seeding by height or grid cell
   because it uses structure the model actually detected. Stalks broken in two by
   occlusion are merged back if their centres are within 12 cm in XY.

2. **Geodesic assignment — the key idea.** A leaf tip from plant A can hang
   physically closer to plant B's stalk than to its own. Straight-line assignment
   hands it to the wrong plant — precisely the failure this project cares about.

   Instead we build a k-nearest-neighbour graph over the points and assign every
   point to whichever seed is nearest **along the graph**. Walking from a leaf tip
   back to its own stalk is a short trip down the leaf; reaching the neighbour's
   stalk means crossing open air, and **edges longer than 5 cm are cut**, so that
   path does not exist. Overlapping leaves therefore stay with the plant they are
   physically attached to.

3. **Occlusion.** Where a leaf hides part of a stalk the points are simply
   missing. The graph routes around the gap as long as the surface connects
   somewhere.

4. **Unreachable points** (10–15%) are left **unassigned**, not forced onto the
   nearest plant — forcing them would quietly corrupt per-plant traits like leaf
   area. They are mostly low debris left over from ground removal.

5. **Fragment rejection.** A real plant is not a small blob of stem with no
   foliage. Instances are rejected unless they have ≥400 points, are ≥15 cm tall,
   and are ≥15% leaf. (One rejected candidate was 699 points, 7 cm tall, with
   *zero* leaf.)

---

## 5. Every parameter, and why

### Step 1 — downsampling
| Parameter | Value | Meaning |
|---|---|---|
| `VOXEL` | 0.004 m | Cube size. Smaller keeps more detail but larger files. |
| `CHUNK` | 4,000,000 | Points read at a time, to bound memory. |

### Step 2 — ground removal
| Parameter | Value | Meaning |
|---|---|---|
| `CLOTH_RES` | 0.05 m | Cloth grid spacing. Smaller follows terrain more closely but can sag between plants. |
| `RIGIDNESS` | 3 | 1 steep / 2 relief / 3 flat. Higher = stiffer = less sag onto plants. |
| `CLASS_THRES` | 0.03 m | Distance from the settled cloth still counted as ground. |
| `DTM_CELL` | 0.10 m | Terrain model cell size. |
| `HAG_THRESHOLD` | 0.03 m | Below this height above ground = soil, dropped. |

### Step 3 — classifier

**Hyperparameters** (settings *you* choose before training):

| Parameter | Value | Meaning |
|---|---|---|
| `ks` | (20, 50, 100) | Neighbourhood sizes for features. |
| `n_estimators` | 500 | Number of trees voting. More = steadier, slower. |
| `max_depth` | 20 | How many yes/no questions deep a tree may go. Limiting it prevents memorising noise. |
| `min_samples_leaf` | 4 | Smallest group a tree may decide on. Higher = smoother, more general. |
| `max_features` | "log2" | Features considered per split. |
| `class_weight` | {stem:3, leaf:1} | Stem is outnumbered ~1:5.7; without this the forest could just answer "leaf" and still score well. |
| `smooth_k` | 96 | Neighbours averaged in post-processing. |
| `conf_threshold` | 0.55 | Below this → black/unknown. |

**Parameters** (what the model *learns* from data) are the thresholds inside
each tree — you never set those by hand. That distinction is worth being clear
on if you are asked.

### Step 4 — instances
| Parameter | Value | Meaning |
|---|---|---|
| `stem_eps` | 0.05 m | DBSCAN radius when clustering stem points into seeds. |
| `merge_xy` | 0.12 m | Seeds this close in XY are treated as one plant. |
| `graph_k` | 12 | Neighbours per node in the connectivity graph. |
| `max_edge` | 0.05 m | Longer edges cut, so the walk cannot jump between plants. |
| `min_plant_pts` / `min_height` / `min_leaf_frac` | 400 / 0.15 m / 0.15 | What counts as a real plant. |

---

## 6. How the settings were chosen

Roughly **30 configurations** were compared. Full logs:
`results/reports/tuning_log.csv` and `smoothing_log.csv`.

| Change | Stem IoU (leave-one-stage-out) |
|---|---|
| baseline: RandomForest, scales (10,20,50) | 0.536 |
| → ExtraTrees instead of RandomForest | 0.552 |
| → scales (20, 50, 100) | 0.583 |
| → `min_samples_leaf=4`, `max_depth=20`, `log2` | 0.598 |
| → **soft smoothing, k=96** | **0.626** |

**+17% overall.**

> **The most important methodological point.** Every choice was made on the
> leave-one-stage-out score, *never* on the random split. This mattered
> concretely: adding neighbourhood scale **k=200** pushed the random split *up*
> to 0.813 stem IoU while pushing generalisation *down* to 0.571. It was
> memorising stage-specific context, not learning. Tuning on the easy metric
> would have shipped a worse model with better-looking numbers.

---

## 7. Honest limitations

- **Stem is the weaker class** (IoU 0.63 cross-stage vs 0.91 for leaf). Stem is
  outnumbered ~1:5.7 in the labels and is what gets hidden when leaves occlude
  it. Hyperparameters are *not* the bottleneck — class weighting moves stem IoU
  by <0.01. **More labelled stem points, especially at the leaf-sheath junction,
  is the highest-value next step.**
- **P1 (230601) has no stem labels** — at that stage the seedlings have no
  resolvable stalk. Its predictions are the least trustworthy.
- **10–15% of points are unassigned** in step 4, by choice rather than by
  failure (see above).
- **Smoothing at k=96 is a compromise.** On mature scans larger smoothing kept
  improving up to k=256; on early scans anything past k=96 started erasing the
  thin stalks. If a presentation focuses on mature scans, raising `smooth_k`
  would look better on those specifically.

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **Point cloud** | A set of 3D points from the laser scanner. No labels, no connectivity — just coordinates. |
| **Voxel** | A small cube of space. Voxel downsampling = keep one point per cube. |
| **CSF** | Cloth Simulation Filter. Drops a stiff virtual cloth on the flipped cloud to find the ground. |
| **DTM** | Digital Terrain Model — a grid storing the ground height at each (x,y). |
| **HAG** | Height Above Ground = `z − DTM(x,y)`. |
| **kNN** | k-Nearest Neighbours — the k closest points to a given point. |
| **Feature** | A number describing a point, computed from its neighbourhood (e.g. linearity). |
| **Eigenvalue** | Output of PCA on a neighbourhood; describes how the points spread along three axes. |
| **Multi-scale** | Computing the same features at several neighbourhood sizes. |
| **Decision tree** | A flowchart of yes/no questions on features, ending in a class. |
| **Random Forest** | Hundreds of decision trees voting; each trained on a random slice of data. |
| **ExtraTrees** | Like Random Forest but split thresholds are chosen randomly — more regularised, faster. |
| **Hyperparameter** | A setting *you* choose before training (tree count, depth). |
| **Parameter** | Something the model *learns* from data (the thresholds inside trees). |
| **Class weight** | Making errors on a rare class count for more, so it is not ignored. |
| **Ground truth** | Hand-made correct labels. The answer key. |
| **Accuracy** | Fraction of all points labelled correctly. Misleading when one class dominates. |
| **Precision** | Of everything called stem, how much really was stem. Low = false alarms. |
| **Recall** | Of all real stem, how much was found. Low = missed. |
| **IoU** | `TP/(TP+FP+FN)` per class. 1.0 = perfect. Stricter than accuracy. |
| **mIoU** | Mean IoU across classes — the headline segmentation metric. |
| **Cohen's kappa** | Agreement corrected for what you would get by guessing. |
| **Hold-out set** | Data hidden during training, used to score honestly. |
| **Leave-one-stage-out** | Train on 4 growth stages, test on the 5th. Tests generalisation. |
| **Overfitting** | Memorising training data instead of learning general rules. |
| **Smoothing** | Post-processing that makes neighbouring points agree. |
| **DBSCAN** | Density-based clustering; groups dense regions, calls sparse points noise. |
| **Geodesic distance** | Distance measured *along* a surface/graph, not straight through the air. |
| **Dijkstra** | The algorithm that finds shortest paths through a graph. |
| **Occlusion** | One object hiding another from the scanner, leaving a hole. |
| **Semantic segmentation** | Labelling each point by *type* (stem/leaf). What step 3 does. |
| **Instance segmentation** | Labelling each point by *which object* it belongs to. What step 4 does. |

---

## 9. If you are asked...

**"Why Random Forest / ExtraTrees rather than deep learning?"**
It needs comparatively little labelled data, trains in about two minutes on a
laptop with no GPU, and — importantly for a project you must defend — it is
interpretable: you can read off exactly which features mattered. A neural
network is a black box and would need far more labelled data. That is a
legitimate engineering trade-off, not a lesser choice.

**"How do you know it isn't overfitting?"**
Every tuning decision was made on leave-one-stage-out, and we can show a case
(k=200) where the random split improved while true generalisation got worse.

**"What would you do next?"**
Label more stem points at the leaf-sheath junction — that is measurably the
binding constraint, not the model.


---

## 10. Step 5 - individual leaf segmentation

**Method (Plan A).** Per plant from step 4: fit the stem centreline (densest stem
column per 4 cm slice, lean extrapolated above the stalk's top) -> attachment
points = leaf points within 5 cm of the stem or the centreline -> cluster them by
height (peaks of a smoothed histogram) and by azimuth (circular-histogram peaks,
so a whorl can split into more than two leaves) -> one seed group per leaf base
-> kNN graph (k=12, edges <=4 cm) -> multi-source Dijkstra -> merge fragments
<150 pts into the neighbour sharing most edges -> unreachable components >=150 pts
become their own (unanchored) leaves.
**Plan B (baseline):** delete the stem, connected components of the leaf graph.

Outputs: `results/leaves/<A|B>/<cloud>/plant_XX_leaves.ply|png`, `_montage.png`,
`leaf_summary.csv` (leaf id, points, midrib length, tortuosity, elongation,
insertion height, tip height). Every evaluated run is in `results/reports/leaf_log.csv`
with its full config.

**Evaluation - read this.** `data/5_leaf_labels/` does not exist yet, so **no
number in this section is accuracy**. `eval_leaves.py` reports *proxy* checks
(leaf count 6-12 on mature plants, leaves >=150 pts, plausible midrib length and
tortuosity, elongated shape, not spanning two stalks, orphan fraction). It also
implements the *real* metrics (count error, Hungarian-matched IoU, precision/recall
@0.5, split/merge counts); they switch on automatically when
`data/5_leaf_labels/plantXX_leafYY.ply` files exist (matched to plants by
coordinates). Odd-numbered plants = tuning set, even = held out.

Search (15 attempts, tuning plants only, proxy score): default 0.654 -> attach-mode /
extrapolation changes barely moved it (0.655-0.673) -> **azimuth-peak splitting 0.804**
(the real fix: upper-whorl leaves differ by azimuth, not height) -> orphan components as
leaves **0.809** (best) -> midrib reassignment 0.800, az_dist=40 0.801, z_bin=0.05 0.799.
Stopped: attempts 13-15 all failed to beat attempt 12, and the 15-attempt budget was spent.
`max_edge` and `min_attach` had no effect at all (the kNN graph is dense, so the 4 cm cap
never binds) - they were not really tuned.

## 10b. Step 5, Plan D - tip-persistence midrib tracing + random walker (BEST)

**Why a new method.** Plans A/C start one seed per leaf *base*. All bases sit in a few cm
around the stalk, so the seed count is unreliable, and wherever two leaves touch a leaf is
reached through its neighbour faster than through its own base - one seed swallows several
leaves (plant 15 in 230629: one "leaf" held five). Plan D recognises a leaf at its **tip**,
where leaves are far apart, and never needs to guess bases, nodes or alternation.

1. **Geodesic distance D** from the stalk through the leaf points (kNN graph, k=12, edges
   cut where surface normals differ by >40 deg: a crease = two leaves touching).
2. **Tips = persistent maxima of D** (topological persistence, union-find sweep). A peak
   counts if D must fall >=13 cm before it merges into a taller peak and it is >=10 cm
   from the stalk: a real leaf tip, not a bump on a wavy margin. One tip = one leaf.
3. **Midrib** of each leaf = shortest path tip -> stalk. Tips are traced farthest first and a
   path stops where it meets an already traced one, so a leaf cannot steal a neighbour's midrib.
4. **Fill the blade with a random walker** seeded by the midribs. Conductance of a kNN edge falls
   with distance, with the change of surface normal (25 deg scale) and with displacement along
   the normal (6 mm: separates stacked layers). The cut falls on the weakest contact.
5. Clean-up: fragments <300 pts merged into the neighbour sharing most edges, unreachable
   components become their own leaves, "leaves" that never rise 8 cm above the plant base
   (weeds/debris) are dropped.
6. **Stalk / sheath clean-up before all of that:** leaf-labelled points within 2.5 cm of the
   stalk axis (below the top of the labelled stalk), and vertical sheet-like leaf points within
   3.5 cm, are moved back to stem. This stops stalk chunks showing up as coloured leaf pieces
   (synthetic: stalk points inside leaves 32% -> ~4%).
7. **Leaf length** = arc length of the tip -> base path, re-centred on the blade, smoothed, ends
   pinned to the real tip and base, plus the stalk-surface-to-first-point gap. (The old
   bin-centroid midribs gave tortuosity 6 on some leaves; now median tortuosity 1.2.)

Code: `pipeline/leaf_tracer.py` (the method), used by `step5_leaf_instances.py --method D`
(now the default). Run `python pipeline/step5_leaf_instances.py`; outputs in
`results/leaves/D/<cloud>/`.

### How it was verified (read this - there is still NO real leaf ground truth)

* **Synthetic benchmark with exact ground truth** (`synth_maize.py`, `bench_synth.py`):
  procedurally generated maize (leaning stalk, alternate leaves, sheaths, arching blades,
  twist, wavy margins, 3-5 mm noise, occlusion, and random-forest-like stem/leaf label errors
  at the stalk). 3 independent sets x 16 plants, easy + hard variant, scored on blade points with
  the same Hungarian-matched IoU / P / R used for real labels. **This ranks the methods on a
  controlled problem; it does not prove real-field accuracy** - the synthetic leaves touch less
  than real ones, so it barely separates the random walker from nearest-midrib growth
  (0.953 vs 0.950 IoU).
* **Real plants, unsupervised checks** (`real_checks.py`): leaf counts, share of leaf points
  farther than 7 cm from their own midrib ("off-ribbon" = merged leaves), end-to-start split
  pairs, adjusted-Rand stability under 75% random subsampling. Sanity checks, not accuracy.
* **Visual** side-by-sides of the same plants: `results/leaves/figures/fig5_A_C_D_real.png`,
  `fig6_montage_D_*.png`.

| Metric (`results/reports/leaf_method_comparison.csv`) | A | B | C | **D** |
|---|---|---|---|---|
| SYNTHETIC easy: mean matched IoU | 0.726 | 0.298 | 0.731 | **0.963** |
| SYNTHETIC easy: precision / recall @ IoU 0.5 | 0.69 / 0.67 | 0.24 / 0.04 | 0.69 / 0.68 | **1.00 / 0.99** |
| SYNTHETIC hard: mean matched IoU | 0.696 | 0.304 | 0.702 | **0.951** |
| SYNTHETIC hard: P / R @ 0.5 | 0.67 / 0.63 | 0.27 / 0.05 | 0.69 / 0.65 | **0.995 / 0.98** |
| SYNTHETIC hard: leaf-count error (mean abs) | 1.83 | 6.9 | 1.77 | **0.10** |
| SYNTHETIC hard: merged leaves (3 sets) | 97 | 14 | 92 | **9** |
| REAL: leaf points far from own midrib (lower = fewer merged) | 20.4% | 36.1% | 17.7% | **4.6%** |
| REAL: mature plants with 6-12 leaves | 77% | 42% | **89%** | 77% |
| REAL: stability under subsampling (ARI) | 0.88 | 0.91 | 0.84 | 0.89 |

Honest reading: on the synthetic benchmark D is far ahead. On the real plants D clearly
separates leaves that A/C merge (off-ribbon 17.7% -> 4.6%, see fig5) but it **does not win the
crude "6-12 leaves" count check** (it over-splits 3 mature plants to >12, under-splits 3 to <6),
because the whorl and fragmentary plants are still ambiguous. The count check is a plausibility
range, not truth.

**Leaf length** on the synthetic plants (215 matched leaves): mean absolute error 2.4 cm
(4.4 %), 87 % of leaves within 10 % of the true length, bias -1.7 cm. It depends on the
assumed stalk radius (`stalk_surface_r`, +-1 cm -> about +-1-4 cm length). Not validated on
real leaves.

**Ablations (synthetic hard + real):** persistence 0.07/0.10/0.13/0.17/0.22 m -> mean leaves
on mature plants 11.1/10.3/9.7/9.0/8.4 (0.13 kept: best share in range, no synthetic loss);
min leaf 150/300/500/800 pts -> 300 kept; random-walker scales (`sig_a`, `sig_p`, `sig_d`)
all on a plateau (IoU 0.951-0.955); layer-jump cut: no effect (such edges never occur);
roots limited to the labelled stalk (instead of the extrapolated axis): synthetic IoU
0.908 -> 0.953 and fewer under-split plants; crease cut off: more fragmentation of lower leaves.

## 10c. Real hand labels, and Plan E (learned tip verifier)

**Real leaf ground truth exists.** `data/4_labels/P2..P5-leaf.ply` hold 56 hand-segmented leaves (scalar field
`scalar_Original_cloud_index` = leaf id). They cover only some leaves of some plants. Six of the 56 are label artefacts
(stray fragments of 1 to 250 points, and one 13,172-point segment that is several leaves painted as one), so scoring uses
hand leaves of 300 to 6,000 points: **43 leaves on 9 plants**. Score = Hungarian-matched IoU on the labelled points; a leaf
is *found* at IoU >= 0.5. Code: `real_gt.py`, `eval_real_gt.py`.

| Method (real leaves, mean IoU) | Score | Found |
|---|---|---|
| B connected pieces | 46.1% | 19/43 |
| leaf_ml learned edges (leave-one-scan-out) | 46.0% | 20/43 |
| A grow from the stem | 63.4% | 30/43 |
| C crease-aware | 70.9% | 34/43 |
| D tip tracing, fixed 13 cm | 78.2% | 36/43 |
| D fixed threshold chosen on the other scans | 77.8% | 37/43 |
| D fixed threshold tuned on these labels (unfair) | 82.8% | 39/43 |
| **E learned tip verifier (leave-one-scan-out)** | **84.8%** | **39/43** |

**The failure that motivated it.** One tip threshold does not fit every growth stage: young plants (P2) want about 4 to 6 cm,
mature plants (P5) about 20 cm (`results/reports/leaf_real_gt.json`, `sweep_per_scan`).

**Plan E.** Method D with one changed decision: generate generous candidate peaks (persistence >= 3 cm), compute 18 numbers
per candidate (`leaf_learn.py`), and let a 400-tree random forest keep the real leaf tips (probability >= 0.5). Labels: per hand
leaf, the candidate farthest from the stalk is the tip, the others are spurious; 51 labelled candidates
(37 tips, 14 spurious). Everything downstream is unchanged.
Run: `python pipeline/step5_leaf_instances.py --method E` (loads `results/model/leaf_tip_verifier.joblib`);
retrain with `train_tip_verifier.py`; honest comparison with `final_real_report.py`.

**Honest limits.** Gain over fixed 13 cm: +6.6 points (95% bootstrap interval 1.3 to 13.0),
6 leaves better, 0 worse, on only 43 leaves. Training set is small (51 peaks).
Labels are partial, so precision cannot be measured. The crowded top of mature plants stays over-split. The final model is
in-sample on the labelled plants; the leave-one-scan-out number is the honest estimate. On computer-made plants E equals D
(IoU 0.964 easy, 0.950 hard). A learned edge affinity for the random walker was not trained: the labels hold almost no
touching-leaf examples.

## 11. Remaining failure cases (honest)

*(added for Plan D)* Still wrong after Plan D: the **upper whorl** (young leaves wrapped
together are cut into curled strips or merged), **fragment "plants"** from step 4, leaves
genuinely torn by a scan gap (split in two), the sheath/stalk boundary (assumed 2.5 cm core),
and no number here is real-field accuracy until leaves are hand-labelled in
`data/5_leaf_labels/`. Leaf lengths on real plants are unvalidated.

*(earlier plans, kept for reference)*

- **No leaf ground truth.** The proxy cannot tell a correct split from a plausible-looking
  wrong one. On the proxy Plan A and Plan B are within noise of each other; the visible
  difference (Plan A splits the merged upper canopy that Plan B lumps - see
  `results/leaves/figures/fig1_planB_vs_planA.png`) is **not yet quantified**.
- **Upper-whorl leaves still merge or fracture** (e.g. plants 04/15 in 230629): young leaves
  sharing an azimuth stay one leaf; one long leaf can be cut in two across a scan gap.
- **Fragment "plants" from step 4** (230629 plants 05, 09, 11, 16) get leaf counts but are
  not real plants; ignore their leaf numbers.
- **Stem labels end ~0.4 m up a 0.7 m plant**, so every upper leaf relies on the extrapolated centreline.
- **Two-column stems** (plant 07) confuse the centreline.
- **Model-change side effects:** stem predictions fell ~35% on 230621 (the clean-up removes
  blobs <150 pts); step-4 unassigned share rose 1.6 pp on 230621 and 0.7 pp on 230629;
  230629 lost two plants; on the held-out leaf plants proxy leaf-plausibility fell 0.83 -> 0.75
  while the tuning plants rose 0.81 -> 0.87 (plant sets differ slightly). Kept because the
  honest metric improved and montages look cleaner; revert via the backup model if needed.
- Plan B depends heavily on the stem label (proxy 0.80 -> 0.60 on tuning plants after the
  stem change); Plan A did not.

## 12. Task B - model improvement log (leave-one-stage-out only)

All rows named `B_*` in `results/reports/tuning_log.csv`, produced by
`pipeline/tuning/12_loso_experiments.py`.

| Change | Stem IoU | mIoU |
|---|---|---|
| baseline ExtraTrees (reproduced) | 0.627 | 0.769 |
| + 4 column features (relative height in column, stem-axis distance, column z-range, density ratio) | 0.681 | 0.804 |
| RandomForest instead of ExtraTrees | 0.693 | 0.813 |
| HistGradientBoosting | 0.565 | 0.738 (rejected) |
| + smoothing rounds=2 (k=96) | 0.700 | 0.818 |
| + stem-blob clean-up, min 150 pts | **0.704** | **0.820** |

Also tried and rejected: smoothing k 64/128/160, stem class weight 1/2/5 (3 stays),
depth / leaf-size / max_features changes. Not tried: local normal variation, extra curvature
scales (k=10/200 were already shown not to help), hard-negative mining. LightGBM is not
installed; sklearn HGB was used instead. `et_model.joblib` now holds the RandomForest
(file name kept for compatibility).

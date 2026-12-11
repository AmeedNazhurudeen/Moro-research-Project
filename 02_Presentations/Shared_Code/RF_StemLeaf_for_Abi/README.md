# Stem and leaf identification (Random Forest) - for Abi

Every plant point (soil already removed) is labelled **stem** or **leaf** from the shape of its neighbours.

## Results (final model)
| Test | Stem IoU | Overall mIoU |
|---|---|---|
| Random 30% of points (optimistic) | 86.5% | 91.9% |
| Unseen growth stage, leave-one-stage-out (honest) | **70.4%** | **82.0%** |

Confusion matrix (random 30%, 45,346 points): stem found 6,588 | stem missed 168 | leaf called stem 863 | leaf found 37,727.
Precision (stem) 88.4%, recall (stem) 97.5%.
Quote the honest 70.4% / 82.0% as the real performance.

## Model
- RandomForest, 500 trees, max_depth 20, min_samples_leaf 4, max_features log2, stem weight 3:1
- 46 features per point: 14 shape features x 3 scales (20, 50, 100 neighbours) + 4 column features
  (shape: linearity, planarity, sphericity, curvature, verticality, anisotropy, eigenentropy, omnivariance, sum of eigenvalues;
  height & density: z-range, z-std, height above ground, radial distance, density)
- Post-processing: average the class probabilities over 96 neighbours (2 rounds); confidence < 0.55 = "unsure"; remove stem blobs < 150 points
- Training data: 151,152 hand-labelled points (22,520 stem, 128,632 leaf) from 5 growth stages (data/4_labels)

## What is in this folder
- `pipeline/rfpipe.py` - shared library (features, IO, metrics)
- `pipeline/step3_train_predict.py` - train + predict (the stem/leaf code)
- `pipeline/tuning/` - the hyperparameter search scripts
- `data/3_ground_removed/` - soil-free clouds (input); `data/4_labels/` - hand labels
- `results/model/et_model.joblib` - trained model (file name says "et" for historical reasons; it is a RandomForest)
- `results/predictions/*.ply` - labelled clouds, open in CloudCompare: brown = stem, green = leaf, black = unsure
- `results/reports/` - metrics, per-stage scores, tuning log, training report
- `results/figures/` - confusion matrix, feature importance, overview images and full-row result images

## Run
```
pip install -r requirements.txt
python pipeline/step3_train_predict.py
```
Features are computed on the first run (a few minutes) and cached. Paths are relative to this folder.
Note: the comments at the top of `step3_train_predict.py` still mention ExtraTrees (used in an earlier round); the final setting is `"model": "rf"`.

## For the time series: per-date labels (easiest way)
`results/labels_per_date/<cloud>_labels.csv.gz` - one row per point: `x, y, z, label` where label 0 = stem, 1 = leaf, 2 = unsure.
The 5 clouds are the 5 scan dates (230601, 230621, 230629, 230705, 230711). Coordinates are the same field coordinates in every date.
```python
import pandas as pd
df = pd.read_csv("results/labels_per_date/G-DRD03-230629_labels.csv.gz")
stem = df[df.label == 0]; leaf = df[df.label == 1]
```
Note: 230601 has no stem labels (plants too small, everything is leaf).

Soil removal (CSF + HAG) and plant instances are not part of this package.

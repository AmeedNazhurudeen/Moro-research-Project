# Prompt for Claude Code (run from inside 01_RF_Pipeline)

Copy everything below the line into Claude Code.

---

You are working in `01_RF_Pipeline`, a point-cloud pipeline for maize plants (PhenoRob RP-02). Read `README.md`, `LEAF_SEGMENTATION_PLAN.md`, `LABELLING_GUIDE.md` and `pipeline/rfpipe.py` first, then the four step scripts.

## Existing pipeline (do not break it)
1. `step1_downsample.py` raw .las -> 4 mm voxel .ply
2. `step2_remove_ground.py` CSF -> DTM -> kNN -> HAG, soil removed
3. `step3_train_predict.py` ExtraTrees stem/leaf (42 multi-scale features, smoothing). Current honest numbers: leave-one-stage-out mIoU 0.768 (stem IoU 0.626); random hold-out mIoU 0.855
4. `step4_plant_instances.py` stem-seeded geodesic plant instances (DBSCAN seeds, kNN graph, Dijkstra)
Primary scans: G-DRD02-230621 and G-DRD03-230629. Hand labels in `data/4_labels` (stem/leaf per stage, no per-leaf labels yet).

## TASK A - individual LEAF segmentation (new step5)
Create `pipeline/step5_leaf_instances.py` (reuse `rfpipe.py` helpers) that splits each plant instance's leaf points into individual leaves.
Method (Plan A in LEAF_SEGMENTATION_PLAN.md): per plant, fit the stem centreline; find leaf attachment points near the stem, cluster by height into leaf bases (one seed per leaf, expect alternating left/right); kNN graph on leaf points with edge cap; multi-source Dijkstra to assign points to leaf seeds; merge tiny fragments; leave unreachable points unassigned; optional midrib-based reassignment.
Also implement a Plan B baseline (remove stem, connected components / DBSCAN on leaf points) so Plan A has something to beat.
Outputs per plant: coloured .ply, PNG, and `leaf_summary.csv` (leaf id, points, length along midrib, height of insertion).

### Validation loop (mandatory, repeat until it passes)
1. Ground truth: I will hand-label individual leaves for a few plants in `data/5_leaf_labels/` (files `plantXX_leafYY.ply`). If none exist yet, build a proxy check first: visual montages plus sanity metrics (leaf count per plant should be roughly 6-12 for mature plants, no leaf with < 150 points, no leaf spanning two stems, no leaf whose midrib length is implausible). Tell me clearly which checks are proxy vs real ground truth.
2. Write `pipeline/eval_leaves.py`: leaf-count error, per-leaf IoU with Hungarian matching, precision/recall at IoU 0.5, mean matched IoU, and over/under-segmentation counts. Log every run to `results/reports/leaf_log.csv` with the config used.
3. Loop: run -> evaluate -> look at the montage PNGs yourself -> diagnose the worst failures (merged leaves, split leaves, orphan points) -> change one thing -> rerun. Tune graph edge cap, base-merge distance, height-clustering bin, fragment threshold, smoothing. Keep a table of attempts. Do not stop at the first decent number; stop when metrics plateau over 3 consecutive different attempts, or after 15 attempts, and say which.
4. Compare against Plan B on the same plants and report both.
Validate on at least two scans (230621 and 230629). Do not tune on the plants you report final numbers for if I have given enough labelled plants - hold some out.

## TASK B - improve the Random forest (ExtraTrees) model
Better stem/leaf predictions feed better seeds and leaf bases, so improve it, judged ONLY on the leave-one-stage-out metric (never the random split; k=200 earlier raised the random score and crashed LOSO - that is overfitting). Ideas to try, one at a time, logging each in `results/reports/tuning_log.csv`:
- features: add stem-axis distance (distance to a fitted vertical centreline per plant), relative height within plant, local normal variation, curvature at more scales, point-density ratios
- class balance: weights, focal-style reweighting, stem-targeted hard-negative mining near the leaf-sheath/stalk junction
- model: compare ExtraTrees vs RandomForest vs HistGradientBoosting / LightGBM on the same features
- post-processing: smoothing k and rounds, confidence threshold, a second-stage stem-continuity cleanup (stems should be one connected vertical column per plant)
- re-run step 4 and step 5 after each accepted change and report the downstream effect on plant and leaf counts, not just mIoU
Keep a change only if LOSO mIoU or stem IoU improves and nothing downstream gets worse. Save the best model to `results/model/` and keep the old one as a backup.

## Rules
- Never delete data or existing results; write new outputs under `results/leaves/` and new log files.
- Work incrementally, run scripts for real and read the output; do not claim a result you did not run.
- If a step is slow, subsample for the search and verify the winner at full scale.
- Set random seeds so results reproduce.

## Final deliverable
At the end give me: (1) a results table of all attempts (config, metrics), (2) the best leaf-segmentation config with final numbers vs the Plan B baseline, (3) before/after numbers for the improved Random forest, (4) 3-4 montage figures I can put in slides, (5) an honest list of remaining failure cases, (6) updated README sections. Also update `PIPELINE.ipynb` to include step 5.

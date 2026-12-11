# LeafMemory: final report (reduced implementation, honest results)

All numbers: `report.json`. Scoring: 43 clean hand leaves (300 to 6,000 points) on 9 labelled plants, Hungarian IoU on labelled points, same protocol as `eval_real_gt.py`. Code: `pipeline/leafmemory/`.

## What was built
- **Tracks** (`tracks.csv`): 20 plant tracks from stem bases, residual shift + Hungarian, 8 cm gate. P2 to P3: 14 of 15 matched (93%); P3 to P4: 11 of 12; P4 to P5: 9 of 10. Stem clusters found per scan: P2 15, P3 17 (after merging duplicates), **P4 12, P5 10**. About half the plants have no detected stem in the late scans, so those plants are not tracked there (a real limit).
- **Observations**: Plan E (learned tip verifier) per tracked plant per date. Verifier for P4/P5 trained only on P2 and P3 hand labels; P2/P3 verifiers are trained on P2+P3 (in-sample, tuning scans).
- **Memory**: remembered leaves (last date, confident ones: >=300 points, >=10 cm) steer tip choice: score = verifier probability + 0.3 x agreement with a remembered tip/midrib, and at most (remembered leaves + 3) leaves per plant.
- **Cross-date identity**: order-preserving DP on insertion height; leaf tables per scan, leaf-id and plant-owner point clouds, growth figure.

## Results (mean IoU on hand leaves)
| Method | P3 (tuning) | P4 (held out) | P5 (held out) |
|---|---|---|---|
| B1 DBSCAN | 0.62 | 0.22 | 0.59 |
| B4 plain Plan E, no time memory | 0.851 | 0.817 | 0.764 |
| **LeafMemory default (pre-specified)** | 0.854 | 0.780 | 0.707 |
| ablation: prior only | 0.851 | 0.817 | 0.757 |
| ablation: cap only | 0.854 | 0.645 | 0.824 |
| exploratory: cap n+5 (chosen AFTER seeing P4/P5) | 0.854 | 0.884 | 0.796 |

B2 (leaf_ml alone) is about 0.46 on this protocol (`../reports/leaf_real_gt.json`). B3 and B5 were not run (see below).

## Hypotheses
- **H1 (time memory beats plain): NOT supported.** The pre-specified setting is worse than plain on both held-out scans (-3.7 and -5.7 points). The memory prior alone changes almost nothing; the leaf-count cap swings P4 down 17 points and P5 up 6. A looser cap (n+5) looks better (+6.7 P4, +3.2 P5) but it was picked after seeing P4/P5, on 10 to 12 found leaves, so it is not evidence.
- **H2 (ownership): NOT tested properly.** No independent owner ground truth exists. `leaf_owner_gt.csv` lists all 50 hand leaves with inferred owners and `true_track_id = ?` for you to fill. Only observation: nearest-stem and geodesic owners disagree for 8 of 50 hand leaves, so those 8 are the ones where the method choice matters.
- **H3 (occlusion): NOT supported.** 36 cases (20/35/50% of a hand leaf deleted): leaf still found plain 67/83/75%, with memory 58/67/58%. Length plausibility was not scored.
- **H4 (pseudo-label retraining): NOT run.** No retraining loop was built; confidences are in the leaf tables only.
- Temporal consistency: 213 matched leaf pairs across dates; 62% do not shrink by more than 10%. Midrib length is noisy, so this is a weak measure.

## Not done / limits
- M2 node detection (ring-based junctions) gave 0 to 21 nodes per plant and was dropped; node rank here is leaf order by insertion height from Plan E. `nodes_P*.csv` are from the dropped detector and should not be trusted.
- No joint row-level Dijkstra with memory priors, no gap bridging, no B3, no B5, no Pheno4D check, and no ablations for node anchoring or bridging (they do not exist).
- `leaf_owner_gt.csv` is in `results/leafmemory/`, not `data/4_labels/` (spec forbids writing to `data/`).
- step4 was run for P4 and P5, adding `results/instances/G-DRD04-*` and `G-DRD05-*`.
- Tiny test set (about 10 found leaves per scan): differences under about 10 points are within noise.

## Take-away
On this data, simple time memory did not improve leaf segmentation over the plain learned-tip method. Remaining gains need stems for the late scans (P4/P5 lose half the plants) and a real memory-driven re-segmentation, not just a tip filter.

# Leaf segmentation explained (beginner version, for explaining to your supervisor)

## 1. The goal in one line
After step 4 we have one point cloud per plant. Step 5 splits each plant's leaf points into individual leaves (leaf 1, leaf 2, ...), so we can later measure each leaf's length, width and area.

## 2. The chain it sits in
1. Remove soil (CSF + HAG).
2. Random forest labels every point **stem** or **leaf**.
3. Step 4 splits the row into **individual plants**, using the stem points as seeds.
4. **Step 5 splits each plant's leaf points into individual leaves.**

Each step uses the output of the one before. A mistake early on is passed down.

## 3. What was done (check `results/reports/leaf_log.csv`, `leaf_method_comparison.csv`, README section 10)
Four methods were built and compared, all geometric:

| Plan | Idea | Result |
|---|---|---|
| B (baseline) | Delete the stem, then every connected blob of leaf points = one leaf | Fails wherever two leaves touch (they get merged) |
| A | Find where leaves attach to the stem, one seed per leaf base, grow outward along the points | Better, but bases are all crowded in a few cm, so seed count is unreliable and one seed can swallow several leaves |
| C | Plan A with leaf orientation awareness | About the same as A |
| **D (best, default)** | Find each leaf by its **tip**, trace its **midrib** back to the stem, then fill the blade around it | Best on every check |

How Plan D works, in plain words:
1. Measure, for every leaf point, the walking distance along the plant surface back to the stalk.
2. A leaf tip is a point that is far from the stalk and stays a local peak (not just a small bump on a wavy edge). One peak = one leaf. Tips are where leaves are far apart, so they are easy to tell apart.
3. The midrib of each leaf = the shortest path from its tip down to the stalk.
4. Fill in the rest of each leaf with a "random walker": every unassigned point is given to the leaf it connects to most strongly. Connections are weak across a crease or between stacked layers, so two touching leaves still get separated.
5. Clean up: tiny fragments are merged into their neighbour, debris is dropped, and points near the stalk that are really stem are moved back to stem.

## 4. Results so far, and how honest they are
**There is no real leaf ground truth yet** (`data/5_leaf_labels/` does not exist). So none of these numbers is real-field accuracy.

| Check | A | B | C | D |
|---|---|---|---|---|
| Synthetic plants (exact answers known): mean matched IoU | 0.73 | 0.30 | 0.73 | **0.96** |
| Real plants: leaf points far from their own midrib (lower = fewer merged leaves) | 20.4% | 36.1% | 17.7% | **4.6%** |
| Real mature plants with 6-12 leaves | 77% | 42% | 89% | 77% |

Say it like this: "On a controlled synthetic benchmark D is far ahead. On real plants it merges far fewer leaves than the others, but we cannot give a real accuracy until leaves are hand-labelled." D does not win the 6-12 count check (it over-splits 3 plants and under-splits 3), because the young leaves wrapped together at the top are still ambiguous.

## 5. Why geometric methods instead of machine learning?
- **ML needs labelled individual leaves.** We have stem/leaf labels only, not leaf-by-leaf. Labelling hundreds of leaves by hand is slow.
- **Small data.** 5 scans, and the plants change a lot between dates. Deep learning on this little data over-fits.
- **Leaves have strong known shape:** a leaf is a long ribbon with one tip, one midrib, attached to the stem. Geometry can use that directly; ML would have to learn it from labels.
- **Explainable and debuggable.** You can see a wrong leaf, know which rule caused it, and fix it. A neural network is a black box.
- **It produces the labels ML would need.** Once the geometric result is checked and corrected by hand, those leaves become training data for a learned method (PointNet++, PointGroup style). That is the sensible next step if more accuracy is needed.

Honest limit: geometric methods have tuned thresholds (distances, angles) and fail on odd plants; ML could generalise better once labels exist.

## 6. How the random forest helps leaf segmentation
- It decides **which points are leaf** at all. Leaf segmentation only runs on those points, so a wrong label here means a wrong leaf.
- The **stem points** give the stalk axis. Leaf bases, distances to the stalk and the tip search all start from the stalk. Better stem labels = better stalk = better leaves.
- Stem points are also the **seeds for plant instances** (step 4), which decide which leaves belong to which plant.
- Mistakes at the stalk/leaf-sheath junction show up as coloured chunks of stalk inside leaves, which is why step 5 has a clean-up that moves such points back to stem.
- The improved model (leave-one-stage-out, the honest test): stem IoU **0.627 -> 0.704**, mIoU **0.769 -> 0.820**. Main gains came from 4 new "column" features (height within the plant's column, distance to the stem axis) and switching ExtraTrees to RandomForest. Note: the saved model is now a RandomForest, so any slide that says "ExtraTrees" should be updated.

## 7. How you can check the results yourself
1. **Look at them.** Open `results/leaves/D/G-DRD02-230621/plant_XX_leaves.ply` in CloudCompare (one colour per leaf). Count leaves by eye and compare with `leaf_summary.csv` for that plant. Also look at `_montage.png` (all plants on one sheet).
2. **Compare methods.** Run `python pipeline/compare_methods.py`, then open `results/reports/leaf_method_comparison.csv`.
3. **Re-run the sanity checks.** `python pipeline/real_checks.py --method D`.
4. **Real accuracy (the important one).** Hand-label 5-8 plants: in CloudCompare segment each leaf and save `plantXX_leafYY.ply` into `data/5_leaf_labels/`. Then run `python pipeline/eval_leaves.py`. It switches automatically to real metrics: leaf count error, matched IoU, precision/recall at IoU 0.5, merged and split leaves.
5. **Leaf lengths.** Measure 5 leaves by hand in CloudCompare and compare with the length column in `leaf_summary.csv`.

## 7. What to tell your supervisor you will do next
Hand-label leaves on a few plants (one young, one mature) to get real accuracy, fix the upper-whorl failures, then decide whether a learned method is worth it using those labels.

# LabelNext — which parts of a plant scan should we hand-label next?

Idea owner: Ameed. Status: proposal, not yet tested. Literature check was a web search only; confirm novelty on Google Scholar and with the supervisors before claiming it.

## 1. The problem in plain words

Every model in our pipeline (stem/leaf Random Forest, leaf-instance model) is limited by hand labels. Labelling a 3D scan point by point in CloudCompare is slow, and today we label wherever it looks easy or wherever we happen to look. Evidence from our own work:

- The stem/leaf forest was trained on 151,152 hand-labelled points. The black "unsure" points sat at leaf-stem junctions, exactly where we had almost no labels (only 5-10% of unsure points had a hand label within 2 cm).
- After 13 junction plants were labelled there (rule-assisted, by Claude, not ground truth), stem IoU on held-out junction plants rose 0.743 to 0.792 and unsure points fell 30-55%.
- The leaf-instance model has only 56 hand-segmented leaves (12, 11, 15, 18 on P2-P5), almost none in crowded spots. Held-out mean leaf IoU is 0.38-0.58.

So: labelling effort is the bottleneck, and where we label matters more than how much.

## 2. The idea

LabelNext is an active-learning loop for plant point clouds. After each round the model says: "label these regions next, because that is where I am most uncertain AND where a label helps most." We label only those, retrain, and repeat. The research question: at the same number of labelled points, does LabelNext give better stem/leaf and leaf-instance segmentation than random or hand-picked labelling?

## 3. Method (algorithm)

Inputs: unlabelled scans P1-P5 (soil removed), a small seed set of labels, a labelling budget B points per round.

```
1  Split each scan into candidate regions R (e.g. 5 cm x 5 cm columns, or supervoxels ~ 200-2000 pts).
2  Train an ensemble of M models (M = 5-10) on the current labels L.
     - bootstrap or different random seeds (Random Forest already gives this: 500 trees = a committee).
3  For every point p, get class probabilities from each model.
     uncertainty(p) = disagreement between models   (vote entropy, or variance of probabilities)
                      or margin = P(top class) - P(second class)
4  Region score
     score(r) = mean uncertainty(p in r)
              x w_junction(r)    larger when r is near a stem-leaf junction or where leaves touch
              x w_time(r)        larger when the same plant (matched across dates) is also uncertain on other dates
              / redundancy(r)    smaller if r looks like regions already labelled (diversity)
5  Pick the top regions until B points are reached (greedy, skipping neighbours of picked regions).
6  Human labels those regions (stem/leaf, or leaf IDs).
7  Add to L, retrain, record accuracy, go to step 3.  Stop at the budget or when accuracy plateaus.
```

Variants to compare (these are the experiment arms):

| Arm | How regions are chosen |
|---|---|
| Random | uniformly at random |
| Uncertainty only | step 4 without the weights |
| LabelNext | full score (uncertainty x junction x time / redundancy) |
| Oracle (upper bound) | use all existing labels |

### Stem/leaf version
Points are labelled stem/leaf. Easy to simulate because we already have 151,152 labels: hide them, let each strategy "ask" for labels from the pool, reveal the true label when asked. No new hand-labelling needed for the first results.

### Leaf-instance version (later)
Labels are leaf IDs. Uncertainty comes from the edge classifier (same-leaf or not) in `leaf_ml.py`: regions where edge probabilities are near 0.5 are where leaves touch. This is where the labels are most missing.

## 4. How to evaluate (what makes it a paper)

- Learning curve: x = number of labelled points (or minutes of labelling), y = stem IoU / mean leaf IoU. Plot all arms; repeat 5-10 runs with different seeds; show mean and spread.
- Metrics we already use: IoU per class, mIoU, accuracy, unsure count. For leaves: mean per-leaf IoU with Hungarian matching.
- Split by scan, never by random points: train on some scans, test on a held-out growth stage (leave-one-stage-out, as in our Test 2). Random point splits overestimate quality.
- A second dataset so it is not just our five scans: Pheno4D (maize and tomato, multiple days) and possibly Eff-3DPSeg's soybean data.
- Label cost: also report minutes of labelling if we time ourselves. Fewer points is not the same as less effort.

## 5. Existing papers and what they leave open

| Paper | What it does | Gap relative to LabelNext |
|---|---|---|
| Rawat et al. 2022, "How Useful Is Image-Based Active Learning for Plant Organ Segmentation?" (Plant Phenomics) | Four uncertainty-based active-learning strategies on 3 plant datasets | Images, whole images chosen, not 3D points or regions |
| Meyer et al., arXiv 2512.05759, label-efficient point cloud segmentation with active learning | Splits point clouds into column regions, uses a network ensemble to choose what to annotate | Urban and indoor data (S3DIS, Toronto-3D, Freiburg), no plants |
| Eff-3DPSeg (Plant Phenomics 2023) | Self-supervised pretraining, labels about 0.5% of points, close to fully supervised | Reduces labels but does not choose where to label; soybean only |
| 3DOGT (Plant Phenomics) | Tracks and segments organs over time starting from first-time-point labels | Propagates labels, does not choose them; assumes good first-day labels |
| Pheno4D (Schunck et al. 2021) | Maize and tomato point clouds with leaf labels consistent over time | A dataset, useful as a second benchmark |
| Magistri et al. 2020, segmentation-based 4D registration | Leaf/stem classification, leaf clustering, and registration over time | Needs per-scan segmentation to start from |
| Marks et al. 2022, Demeter (ICCV 2025) | Fit parametric leaf models to partial points | Model fitting, not label selection |

Gap, stated carefully: I did not find active learning that chooses what to label in plant point clouds, nor one that uses growth stage (the same plant on other dates) as part of the selection. A web search can miss papers, so this must be verified.

## 6. What you need to know to work on it

Concepts to understand, in order:

1. Active learning basics: pool-based setting, query strategy, labelling budget, cold start (the first round has few labels).
2. Uncertainty measures: least confidence, margin, entropy, and committee disagreement (query-by-committee / vote entropy). A Random Forest gives probabilities for free.
3. Why uncertainty alone fails: it picks redundant, noisy regions. Batch selection with diversity fixes this (cluster the uncertain regions or penalise similarity to already-picked ones).
4. Calibration: forest probabilities are not true probabilities. We already saw this: the 0.55 unsure threshold is a calibration choice.
5. Evaluation hygiene: learning curves, several random seeds, hold out whole scans. One lucky run proves nothing.
6. Point cloud basics you already use: kNN graphs, local PCA features (linearity, planarity), voxel/supervoxel regions, geodesic distance.
7. Plant biology: maize has one leaf per node, alternating left/right along the stem. This is the junction weight in step 4.
8. Pitfall, learned the hard way here: labelling convention matters. Our hand labels use a looser stem extent than my 2.5 cm rule, and that shifted leave-one-stage-out IoU by about 2 points. Write one labelling rule down and keep it.

Tools: Python, scikit-learn (RandomForest, ensembles), scipy cKDTree, CloudCompare for labelling, the existing code in `01_RF_Pipeline/pipeline` (`rfpipe.py`, `step3_train_predict.py`, `leaf_ml.py`).

## 7. Plan

| Step | Work | Output |
|---|---|---|
| 1 (days) | Simulation on stem/leaf: hide 151,152 labels, run Random vs Uncertainty arms | First learning curves |
| 2 | Add junction and diversity weights, full LabelNext arm | Ablation: which weight helps |
| 3 | Leaf-instance version on `leaf_ml.py` edge probabilities | Leaf IoU curves |
| 4 | Real round: label the regions it picks (about 10-15 leaves in P4, P5) and re-measure | A real, non-simulated result |
| 5 | Second dataset (Pheno4D) | Generalisation |
| 6 | Write-up | Paper draft |

## 8. Risks

- If random selection is almost as good, the headline becomes "smart selection gives little gain". Still reportable, but weaker.
- Our labels are few; learning curves may be noisy. Use many seeds.
- Real rounds need your labelling time.
- Novelty must be checked properly (Google Scholar: "active learning" "plant point cloud", "annotation-efficient" "organ segmentation").
- Our junction labels were rule-assisted by Claude, not manual ground truth; do not present them as such.

## 9. Overlap with the team

Deniston (plant/stem tracking across dates) and Abi (leaf junctions, leaf growth) are not working on label selection. LabelNext helps both by improving leaf segmentation. Use Deniston's plant matches for the time weight rather than re-doing matching, and ask Abi what exactly she tracks.

## Sources
- Rawat et al. 2022, Plant Phenomics: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8897744/
- Meyer et al., label-efficient point cloud segmentation with active learning: https://arxiv.org/pdf/2512.05759
- Eff-3DPSeg: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10395505/
- 3DOGT (Plant Phenomics): https://doaj.org/article/3ce6939ede444e358d50fddedbe0ac30
- Pheno4D: https://pmc.ncbi.nlm.nih.gov/articles/PMC8372960
- Magistri and Chebrolu, 4D registration: https://www.ipb.uni-bonn.de/pdfs/magistri2020iros.pdf
- Marks et al. 2022: https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/marks2022icra.pdf
- Demeter, ICCV 2025 supplemental: https://openaccess.thecvf.com/content/ICCV2025/supplemental/Cheng_Demeter_A_Parametric_ICCV_2025_supplemental.pdf

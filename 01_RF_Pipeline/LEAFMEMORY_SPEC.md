# LeafMemory — technical specification (for Claude Code to build autonomously)

Owner: Ameed. Folder: `01_RF_Pipeline`. Status: proposal, untested. Everything below is a hypothesis to test, not a result.

## 0. Prompt to paste into Claude Code (run it from this folder)

> Read `LEAFMEMORY_SPEC.md` completely, then implement it end to end without asking me questions. Work phase by phase (section 9). After every phase run its checks, write what you did and the numbers to `results/leafmemory/RUNLOG.md`, and continue. Never modify `data/` or existing files in `results/predictions`, `results/model`, `results/reports`; write only to `results/leafmemory/` and new files in `pipeline/leafmemory/`. If something fails or a hypothesis is not supported, say so plainly in the log and in the final report. Stop when the definition of done (section 11) is met, then summarise in 10 lines.

## 1. One-paragraph idea

A maize leaf grows from a fixed node on its stem, so a leaf's identity is stable in time even when the leaf itself changes shape, droops onto a neighbouring plant, or is partly hidden. LeafMemory keeps a per-plant "memory" of leaves (node rank, midrib, size) from earlier scans and uses it to (a) seed and constrain leaf instance segmentation in later, crowded scans, (b) assign every leaf to the plant it grows from, even when it lies in the neighbour's space, and (c) bridge occlusion gaps. Confident results become pseudo-labels that retrain the leaf model for the next date, so the July scans need no hand labels.

## 2. Hypotheses and claims to test

- H1 (time memory): on scans whose hand labels are never used for training (P4, P5), LeafMemory has higher mean per-leaf IoU than the plain leaf model and than last semester's DBSCAN.
- H2 (ownership): leaf-to-plant assignment is correct more often than "nearest stem" or "nearest plant instance", especially for leaves that overlap a neighbour.
- H3 (occlusion): when we artificially delete part of a leaf, LeafMemory still returns the right leaf identity and a plausible length.
- H4 (self-training): retraining the edge model on confident pseudo-labels improves later dates versus no retraining.

Report all four honestly, including negative results.

## 3. Repository facts (verified in this folder)

Root `01_RF_Pipeline`. Python modules in `pipeline/`:
- `rfpipe.py`: `ROOT, GDIR (data/3_ground_removed), STAGES (dict P1..P5 -> G-DRD0x-<date>.ply), LABEL_DIR (data/4_labels), RESULTS, MODEL_FILE, cached_points(file), write_ply(path, pts, rgb), labels_to_rgb, predict_cloud(file, bundle), match_indices(cloud_pts, label_pts, tol)`. NOTE: `match_indices` returns unique sorted indices, so it cannot map labels to segment ids. Use `cKDTree(pts).query(label_xyz)` with a 1e-3 distance cut, as `leaf_ml.py:load_stage` does.
- `step3_train_predict.py`: stem/leaf Random Forest. Predictions in `results/predictions/<G-DRD..>__pred.ply`; colour code in the red channel: 150 = stem, 60 = leaf, 0 = unsure (black).
- `step4_plant_instances.py`: stem-seeded geodesic plant instances; outputs currently exist only for P2 and P3 (`results/instances/G-DRD02-230621`, `G-DRD03-230629`). Run it for P4 and P5 first (Phase 1).
- `make_junction_labels.py`: `fit_axis(pts, pred, z0, cx, cy, z_top)` fits a stalk centre-line in 3 cm slices; reuse for stem axes.
- `leaf_ml.py`: first learned leaf segmenter. kNN graph (K=10) on leaf points, edge features, Random Forest "same leaf?" classifier, connected components. Functions: `load_stage, node_features, edge_features, graph, build, components, score_instances, make_rf`. Reuse and extend, do not rewrite.

Scans: P1 = 2023-06-01, P2 = 06-21, P3 = 06-29, P4 = 07-05, P5 = 07-11 (gaps 20, 8, 6, 6 days). One crop row about 7.8 m long running roughly along y (direction about (0.1, 0.995)). Coordinates are UTM (x about 357660, y about 5610170, z about 222); work in float64 and subtract an origin for features. Soil is already removed; voxel size 4 mm; P3 has about 436k points.

Hand leaf labels: `data/4_labels/P?-leaf.ply`. Each file is a CloudCompare merge; the scalar field `scalar_Original_cloud_index` is the leaf-segment id. Counts: P2 12, P3 11, P4 15, P5 18 segments (P1 tiny, ignore). These are only a SUBSET of the leaves in each scan, and a few segments are bad (P5 id 17 has 13k points and probably holds several leaves; ids 3 and 14 have 17 and 1 points). Do not treat unlabelled points as "not a leaf".

Baselines already measured (leave-one-scan-out, `results/reports/leaf_ml_eval.json`, threshold 0.85): mean leaf IoU P2 0.53, P3 0.58, P4 0.41, P5 0.38. Beat these.

Junction labels (rule-assisted, not ground truth): `data/4_labels_extra*`. The current stem/leaf model is junction-trained, so it predicts fewer stem points than the old one.

## 4. Data model

- Plant track: `track_id`, per date: stem base xy, stem axis polyline, node list.
- Node k of a plant at a date: `rank k` counted from the base, height `z_k`, azimuth `theta_k` (angle around the stem), junction 3D point.
- Leaf: `(track_id, node_rank, date)` plus point indices, midrib polyline, geodesic length, width, confidence, status in {observed, bridged, remembered_only, new}.
- Memory: dictionary keyed by `(track_id, node_rank)` holding the last confident leaf (midrib, length, point set, date).

## 5. Modules (build in `pipeline/leafmemory/`)

### M1 data and plants
Load each scan: points, class (stem/leaf/unsure) from predictions, plant instances (step4). Verify plant counts per scan (expected about 19-21 on P3) and fix obvious failures (duplicate bases) only inside this module.

### M2 stem axis and nodes (per plant, per scan)
1. Fit the centre-line with `fit_axis` from the stem base up (slices of 3 cm).
2. Junction detection: slice leaf points within 6 cm horizontal distance of the axis in 1 cm height bins; a leaf attaches where a connected group of leaf points leaves the axis radially. Cluster across bins into nodes; record `z_k, theta_k`.
3. Phyllotaxis sanity: successive azimuths should differ by roughly 180 degrees (alternate). Flag nodes that break it, do not delete them.
4. Output a node table CSV per scan.

### M3 cross-date matching
1. Plants: stem base xy of every plant per scan. Estimate a residual rigid translation between consecutive scans (median shift of nearest base pairs, then ICP on base points); Hungarian assignment with a 8 cm gate. Unmatched = new, lost, or missed stem. Write `tracks.csv` (track_id, scan, base_x, base_y, matched flag). If the user supplies Deniston's track table, prefer it and compare.
2. Nodes inside a matched plant: lower nodes keep their height, upper ones move up as internodes grow. Match order-preservingly (dynamic programming on node heights with a penalty for skipped nodes). Rank from the base is the primary key, height difference the check.

### M4 reference segmentation at the earliest clean date
For P2 (then P3): per plant, seed one leaf per node, segment with the edge model plus geodesic growth (M5 without memory). Clean up fragments under 150 points. Optionally use the hand leaves of P2 and P3 only for training the edge model (never the evaluated scan).

### M5 propagation to the next date (the core)
For each matched plant and node k with a remembered leaf:

```
seed(k)      = leaf points within rho (default 4 cm) of junction_k at the new date
               if no junction seen (occluded): seed at the remembered midrib base projected onto the new stem, flag low confidence
prior(p, k)  = distance from point p to the remembered midrib of leaf k,
               scaled by growth tolerance g(dt) = g0 + g1*dt   (leaves lengthen at the tip and the base stays put)
graph        = kNN graph on all leaf points of the row (not per plant), K=10
edge cost    w_ij = d_ij * (1 + a*(1 - p_same_ij))  +  b * 0.5*(prior_i + prior_j)
run multi-source Dijkstra from ALL seeds of ALL plants at once
point p gets the label of the cheapest seed; margin(p) = second best cost - best cost
margin < tau  -> "ambiguous"
```

Ownership comes out of this: a leaf belongs to the plant of the seed that owns it, not to the plant nearest in space. That is how a leaf that drooped onto the neighbour stays with its own plant.

New leaves: junctions at the new date with no remembered node (top of the plant) create seeds with status `new`. Leaves that disappeared (senescence) stay in memory with status `remembered_only` and are not forced onto points.

Occlusion handling:
- gap bridging: allow edges up to 6 cm along the remembered midrib direction, so a leaf split by a hole is rejoined;
- hidden base: see seed rule above;
- hidden tip: the leaf ends where the cost exceeds a limit, length is reported with a "truncated" flag;
- leaf pairs that overlap in space: separate by node rank and prior, not by proximity.

### M6 confidence and self-training
Confidence of a leaf = mean of: normalised margin, mean `p_same` along its edges, midrib continuity, and growth plausibility (length should not shrink by more than 10 percent between dates). Keep leaves above a threshold as pseudo-labels (record how many). Retrain the edge Random Forest on pseudo-labels from dates before the evaluated one (plus hand labels of earlier dates), then rerun M5 for the next date. Two rounds per date at most.

### M7 evaluation (protocol is strict)
- Hold-out rule: the hand leaves of an evaluated scan are never used for training or tuning; tune thresholds only on P2/P3.
- Metrics: mean per-leaf IoU with Hungarian matching (reuse `leaf_ml.score_instances`; also report a variant that counts only points inside the hand-labelled leaves, because labels cover a subset), number of leaves with IoU >= 0.5, over-merge and over-split counts.
- Ownership accuracy: create `data/4_labels/leaf_owner_gt.csv` template (scan, leaf_segment_id, true_track_id) listing every hand leaf; fill what can be inferred from the leaf's attachment point to the nearest stem axis, and mark uncertain rows `?` for the user to check. Report accuracy on confirmed rows only, versus baselines "nearest stem" and "nearest plant instance".
- Temporal consistency: share of leaves that keep their node rank across dates and have non-decreasing length.
- Baselines: B1 DBSCAN on leaf points (last semester), B2 `leaf_ml` edge model alone (existing numbers), B3 propagation with plain Euclidean nearest seed, B4 no time memory (seeds from junctions only), B5 no pseudo-label retraining.
- Ablations: remove (a) node anchoring, (b) midrib prior, (c) bridging, (d) retraining. Run each on P3, P4, P5.
- Occlusion stress tests on P3 and P4 (automatic): (i) delete a random 20, 35 and 50 percent patch of a labelled leaf and check identity and length; (ii) move a leaf's points toward a neighbour so it overlaps (shift by up to 15 cm) and check ownership. Report accuracy curves.

### M8 outputs (all in `results/leafmemory/`)
- per scan: `<scan>__leaf_ids.ply` (colour = leaf), `<scan>__plant_owner.ply` (colour = plant), `<scan>__leaf_table.csv` (scan, track_id, node_rank, leaf_id, n_points, geodesic_length, width, area_proxy, confidence, status), `nodes_<scan>.csv`, `tracks.csv`
- figures: row side view per scan (as in `results/figures/Leaf_instances_ML_all_scans.png`), ownership map with arrows for leaves lying in a neighbour's space, per-plant leaf growth curves over the 5 dates, ablation bar chart, occlusion curves
- `report.json` with every number, `RUNLOG.md`, and `FINAL_REPORT.md` (1-2 pages: method, tables, honest limitations)

## 6. Parameters to start with (tune on P2/P3 only)
K=10, rho=4 cm, bridge gap 6 cm, a=3, b=1, tau chosen so about 5-10 percent of leaf points are ambiguous, confidence threshold at the 60th percentile, fragment size 150, growth tolerance g0=3 cm, g1=1 cm per day.

## 7. Known pitfalls
- Hand labels are a subset; segments can be merged (P5 id 17) or tiny (ids 3, 14). Filter segments under 50 points and flag merged ones; do not count them as failures.
- `match_indices` loses the segment id; use the KD-tree mapping.
- Large UTM coordinates cause precision loss in float32; use float64 and subtract an origin.
- Stem predictions are sparse on some plants; plant matching must tolerate missing stems (use leaf cluster centroids as a fallback for the base position).
- Plant counts from step4 can include debris; check before matching.
- Do not use the evaluated scan's hand leaves for tuning.
- Leaves change a lot in 6-8 days; memory must tolerate growth, not demand overlap.

## 8. Related work (to cite and to position against; verify before claiming novelty)
- 3DOGT, organ tracking and segmentation from first-time-point labels (Plant Phenomics): https://doaj.org/article/3ce6939ede444e358d50fddedbe0ac30
- Magistri and Chebrolu, segmentation-based 4D registration: https://www.ipb.uni-bonn.de/pdfs/magistri2020iros.pdf
- Pheno4D dataset: https://pmc.ncbi.nlm.nih.gov/articles/PMC8372960
- Heiwolt et al., statistical shape representations for temporal registration of leaves: https://arxiv.org/pdf/2209.11526
- Leaf-rank tracking of maize leaves along the stem (found by search; locate the exact reference before citing).
- Marks et al. 2023 RA-L and Weyler et al. WACV 2022 for field-robot leaf and plant instance segmentation.

What would be new, stated modestly: field-robot row scans (sparse, occluded, neighbouring plants), joint leaf-to-plant ownership, occlusion bridging, and pseudo-label retraining across dates, tested with a strict hold-out of later scans. It is an adaptation, not a new principle. A second test on Pheno4D (optional Phase 5) shows it is not specific to our scans.

## 9. Phases (do in order, log after each)
1. Setup: create `pipeline/leafmemory/`, `results/leafmemory/`; run step4 for P4 and P5 if missing; verify plant counts; write `RUNLOG.md`.
2. M2 + M3: nodes, junctions, tracks. Check: node counts per plant are plausible (maize at these dates has about 4-9 leaves); plants matched P2-P3 above 90 percent.
3. M4 + M5 on P2 to P3 only. Score against the P3 hand leaves. If mean IoU is below the 0.58 baseline, debug before moving on and say so in the log.
4. Chain P3 to P4 to P5 with M6 retraining; score on P4, P5 hand leaves (held out).
5. Ablations, baselines, occlusion stress tests, ownership accuracy; optional Pheno4D check.
6. Figures, tables, `FINAL_REPORT.md`.

## 10. Rules for Claude Code
- Autonomy: do not ask questions; make reasonable choices and record them in `RUNLOG.md`.
- Safety: never edit or delete anything in `data/`; do not overwrite existing predictions, models or reports; no new dependencies without noting them (needs numpy, scipy, scikit-learn, plyfile, matplotlib; optionally gudhi is NOT needed here).
- Reproducibility: fix random seeds; save every intermediate result so a phase can restart.
- Performance: test on a single plant or crop first; the full row is 200k-450k points per scan; use sparse graphs and cache features in `results/leafmemory/_cache`.
- Honesty: report all numbers, including failures; label rule-assisted junction labels as not ground truth; never tune on evaluated hand leaves.

## 11. Definition of done
- Tracks, nodes, leaf instances and plant-owner point clouds exist for P2-P5, with the CSV tables.
- The held-out scores for P4 and P5 are reported next to B1-B5 and the four ablations.
- Ownership accuracy, occlusion curves and the growth-curve figure exist.
- `FINAL_REPORT.md` states which hypotheses held (H1-H4) and which did not, with the limitations.

## 12. How Ameed runs it
Open a terminal in `01_RF_Pipeline`, start Claude Code (`claude`), paste the prompt in section 0. Come back to `results/leafmemory/FINAL_REPORT.md`. Meanwhile tell Abi and Deniston what you are building and ask Deniston for his track table (T-IDs) so the matching can be compared.

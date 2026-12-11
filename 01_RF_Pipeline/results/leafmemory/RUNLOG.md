# RUNLOG (LeafMemory)

- Phase 1: ran step4 for P4 (12 plants) and P5 (10 plants); P2 15, P3 19 (17 after dedupe). Late scans miss many stems.
- Phase 2: `lm_tracks.py` -> 20 tracks, matches 14/15, 11/12, 9/10. `lm_nodes.py` ring-junction detector gave 0-21 nodes per plant (not plausible); dropped, node rank = Plan E leaf order by insertion height.
- Decision: P2/P3 verifier trained on P2+P3 (single-class if one scan only); P4/P5 verifier on P2+P3 only. Hand labels of P4/P5 never used for training.
- Phase 3/4: memory selector (`lm_memory.py`): default W=0.3, cap n+3 -> P3 0.854, P4 0.780, P5 0.707 (plain 0.851/0.817/0.764). Below baseline on held-out scans; reported.
- Ablations run on P4/P5 for information only (prior only, cap only, W=0.15, cap n+5). cap n+5 gave 0.884/0.796 but was chosen after seeing P4/P5: exploratory.
- B1 DBSCAN eps 0.015/0.02/0.03: best 0.215-0.59 on P4/P5.
- Occlusion test `lm_occl.py`: 36 cases, plain better than memory.
- `lm_final.py` wrote leaf tables, leaf-id/owner PLYs, figures, report.json, leaf_owner_gt.csv.
- Not done: H4 retraining, B3, B5, bridging, row-level Dijkstra, Pheno4D.

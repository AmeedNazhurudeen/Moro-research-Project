# LeafMemory v2 (fix of the reduced v1)

Why v1 looked broken: (1) only 11-12 hand leaves per scan, one leaf = ~7 points; (2) hard cap (remembered + 3) cut real leaves on a few plants; (3) P3 was scored with a verifier trained on P3 labels, so only P4/P5 were held out; (4) memory only filters tips, which the verifier already does.

v2 (`pipeline/leafmemory/lm_memory2.py`, `run_v2.py`, `paired_v2.py`): verifiers for P2 and P3 trained on P2 hand labels only (P3 becomes a fair scan; P4/P5 verifier P2+P3); soft cap (tips beyond remembered+3 kept if verifier p >= 0.8); W=0.3, THR=0.5 fixed before scoring P4/P5 (P3 insensitive to every setting tried: 0.851-0.854).

| mean IoU | P3 | P4 | P5 |
|---|---|---|---|
| plain E | 0.851 | 0.817 | 0.764 |
| v1 hard cap | 0.853 | 0.776 | 0.826 |
| v2 soft cap | 0.853 | 0.800 | 0.823 |
| prior only, no cap | 0.851 | 0.817 | 0.757 |

Paired over 33 hand leaves (P3-P5): plain 0.816, v2 0.831, mean diff +0.015, bootstrap 95% CI [-0.020, +0.048], 6 better / 1 worse / 26 within 0.02. Plants with >16 leaves: plain 5 (max 31), v2 1 (max 19).
Note: v1 numbers differ from FINAL_REPORT.md (P5 0.707 there) because the old chain used a P3 verifier trained on P3 labels; the chain is sensitive to one leaf.
Conclusion: small positive trend, not significant. Memory helps mostly by removing over-fragmentation. Still not done: node-anchored growing, stems for late scans, retraining.

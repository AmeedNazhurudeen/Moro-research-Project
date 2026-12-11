# Next task: individual LEAF segmentation (plan for the week)

Where we are: step 3 gives stem vs leaf per point, step 4 gives plant instances. Goal now: split each plant's leaf points into individual leaves (leaf 1, leaf 2, ...), so leaf length/width/area/angle can be measured per leaf.

## Why it's hard
Leaves of one maize plant overlap and touch near the stem, and neighbouring plants' leaves touch too. Plain clustering (DBSCAN on leaf points) merges touching leaves, so we need the stem to organise them.

## Recommended method (Plan A): stem-anchored geodesic leaf growing
Reuses what already works (geodesic growing from step 4), applied one level down.

1. Work inside one plant instance (output of step 4). Take stem points and leaf points separately.
2. Fit the stem centreline (ordered points up the stalk).
3. Find leaf attachment points: leaf points that are closest to the stem (within a few cm), along the centreline. Cluster them by height; each cluster is one leaf base. Maize has alternating leaves, so also check left/right alternation.
4. Each leaf base = one seed. Build the kNN graph on leaf points (edges capped ~3-5 cm), run multi-source Dijkstra from the seeds, assign each leaf point to the nearest seed along the graph.
5. Clean up: merge tiny fragments into the neighbouring leaf, leave unreachable points unassigned (same rule as step 4).
6. Optional refinement: trace each leaf's midrib (geodesic path base to tip) and re-assign points by distance to the midrib, which fixes leaves that cross.

Why this fits: it needs no new labels, it is explainable, and failure modes are visible (merged or split leaves).

## Fallback / comparison methods
- Plan B, connected components after removing the stem: fast baseline, works for young plants with separated leaves, fails where leaves touch. Use it as the baseline to beat.
- Plan C, learned instance segmentation (PointNet++ plus offset/clustering heads, or PointGroup / ForAINet style): best accuracy in literature but needs per-leaf labels for many plants. Only worth it if Plan A plateaus and you can label ~20-30 plants.

## Labels and evaluation
- Hand-label individual leaves on ~5-8 plants (CloudCompare: segment each leaf, name leaf_01...). One young + one mature plant minimum.
- Metrics: leaf count error, per-leaf IoU with Hungarian matching (precision/recall at IoU 0.5), and then downstream leaf length error vs hand measurement.

## Suggested week
- Day 1: choose 2 plants (one easy, one crowded), label leaves, write evaluation script.
- Day 2: Plan B baseline + numbers.
- Day 3-4: Plan A (stem centreline, leaf bases, geodesic growing).
- Day 5: tune (graph edge cap, base-merge distance), figures for slides.
- Day 6-7: results table, slides, write-up.

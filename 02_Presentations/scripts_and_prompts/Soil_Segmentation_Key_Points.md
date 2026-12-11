# Soil Segmentation — Key Points Per Slide
*The must-remember items for each slide. Glance at this right before you present.*

---

## Slide 1 — The Problem

- Raw scan = soil + plant points mixed, zero labels. Job: classify every point as one or the other.
- This is the FIRST cleaning step — every later task (instance segmentation, structure, traits) depends on this being right.
- Old method: lowest 5% of points per cell = "ground." Failed because stems/noise near soil got counted as ground too, corrupting the height reference.

**One-liner if put on the spot:** "The old method assumed the lowest points are always soil — but a short stem is also low, so it fooled the method."

---

## Slide 2 — How CSF + HAG Works

- **CSF** = Cloth Simulation Filter. Virtual cloth dropped on the (flipped) cloud settles onto the terrain, bridging over short plants, because it's stiff.
- Full CSF can't run on 50M points at once (needs everything in memory) → run it on a **subsample** only.
- **DTM** = the resulting ground-height grid (5cm cells). Gaps filled in with **kNN** (borrow height from nearby cells).
- **HAG** = `height = point Z − ground Z`. One subtraction per point, using the DTM lookup. Tall → plant. ~0 → soil.
- Design logic: expensive step (CSF) runs once on a small sample; cheap step (HAG) runs on everything.

**One-liner if put on the spot:** "We do the hard work once on a small sample to build a height map, then a simple subtraction classifies every point in the full scan."

---

## Slide 3 — How We Measure Success

- **Ground truth** = a human manually hand-labeled real soil/plant points. This is the answer key everything else is checked against.
- **Accuracy** = % of ALL points correct (soil + plant combined).
- **Precision** (plant) = of points called "plant," what % really were. Low = false alarms.
- **Recall** (plant) = of real plant points, what % got caught. Low = missed points.
- **F1** = one score balancing precision and recall.
- **Important trap:** soil vastly outnumbers plant points, so accuracy alone can look great even if plant classification is bad. That's why precision/recall get reported separately per class.

**One-liner if put on the spot:** "Accuracy alone can be misleading here because soil dominates the point count — that's exactly why we also report precision and recall per class."

---

## Slide 4 — Results

- **Big maize (230621):** 99.55% accuracy, plant precision 96.14%, plant recall 99.85%. Strong across the board — tall plants give a clean height signal.
- **Small maize (230601):** 99.75% accuracy (even higher!) but plant precision crashes to **65.36%**. Overall accuracy hides this — the class-imbalance trap from slide 3, in action.
- **Why it happens:** young plants sit so close to the soil that their height overlaps with soil noise — the method can't tell them apart by height alone.
- **State this proactively, don't wait to be asked:** it's a known, understood limitation, not a hidden flaw.
- **If asked "what's next":** combine height with a second signal (point density, or color/intensity) so short plants aren't judged on height alone.

**One-liner if put on the spot:** "Overall accuracy stays high because soil dominates the cloud — the real story is in plant precision, which drops because short plants and soil noise sit at nearly the same height."

---

## The single hardest question to be ready for

**"Why does accuracy stay high on small maize even though plant precision is so low?"**
→ Because soil points vastly outnumber plant points in the cloud. Getting soil right (which is easy) keeps the overall accuracy number high, even while plant points are being misclassified at a much higher rate. This is exactly why the deck shows precision/recall per class instead of just one accuracy number — a single overall number would have hidden this problem completely.

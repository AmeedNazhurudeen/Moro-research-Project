# Soil Segmentation (Task 1.1) — Study Notes
*Built from your team's existing deck: `Soil Segmentation/RP02_02_07_26 .pptx`, slides 7–11*
*Goal: be able to explain this out loud, without reading, before Monday.*

---

## 1. What problem is this solving?

Every raw laser scan is a mix of two things sitting in the same file: **soil points** and **plant points**. Task 1.1's only job is to split every single point into one of those two buckets. Nothing about stem vs leaf yet — that's a separate, later task. Just: is this point ground, or is it plant?

Think of it as the very first cleanup step before anything else in the pipeline can happen.

---

## 2. The method that DIDN'T work well (RP01, the old approach)

For every small patch of ground, take the **lowest 5% of points** in that patch and call them "ground."

**Why it failed:** stems and noise sitting close to the ground got mistaken for soil. Low-lying plant material contaminated the "lowest 5%" estimate, so the ground-height guess was often wrong — which meant everything measured relative to it (like height-above-ground) was also wrong.

This matters because your team will likely ask "why not just use the simple method" — and the honest answer is: they tried it, it wasn't accurate enough, here's the fix.

---

## 3. The method that DID work: CSF + HAG

### CSF = Cloth Simulation Filter

Picture the whole point cloud flipped upside down. Drop a stiff piece of cloth on top of it. Gravity pulls the cloth down, but because it's stiff, it can't poke through every gap — it drapes over the general terrain shape while bridging over short plants sticking up. Wherever the cloth settles, those are the ground points.

This is a real, established algorithm (not invented by your team) — they applied it to this dataset.

**The catch:** CSF needs every point loaded into memory at once. Your scans are ~50 million points. Running full CSF on that is impractical for an automated pipeline.

### The workaround: CSF on a subsample + DTM + HAG

1. **Load raw data** — the full cloud, soil and plants mixed together.
2. **Run CSF on a subsample** — a thinned-out copy of the cloud, small enough for CSF to handle. The cloth settles → gives rough ground points.
3. **Build the DTM (Digital Terrain Model)** — a height map: a grid laid over the field, 5cm × 5cm cells, each holding "the ground height here." Some cells have no data from the subsample (gaps) — those get filled in using **kNN** (borrow the height from nearby cells that do have data).
4. **Run HAG (Height Above Ground) on every point in the FULL cloud** — simple subtraction:

   ```
   height = point's Z − DTM ground height at that point's (x,y) location
   ```

   Small height → soil. Large height → plant.

**Say this out loud once:** "We run the expensive step (CSF) on a small sample to keep it fast, use that to build a height map of the whole field, then use simple subtraction to classify every point in the full 50-million-point cloud."

---

## 4. The actual results — memorize these numbers

### Big/mature maize (`230621`, 35.8 million points)

| Metric | Value |
|---|---|
| **Overall accuracy** | **99.55%** |
| Ground — precision / recall | 99.98% / 99.52% |
| Plant — precision / recall | 96.14% / 99.85% |
| Misclassified points | 159,826 out of 35.8M |

### Small/early-stage maize (`230601`, 22.5 million points)

| Metric | Value |
|---|---|
| **Overall accuracy** | **99.75%** (even higher!) |
| Ground — precision / recall | 99.96% / 99.79% |
| Plant — precision / recall | **65.36%** / 91.76% ⚠️ |
| Misclassified points | 55,757 out of 22.5M |

**The one thing to understand deeply:** overall accuracy looks great on BOTH datasets, but plant precision collapses to 65% on small plants. Why? Because young plants sit very close to the ground physically, so the HAG "height above ground" signal is weak — a short plant and a small soil bump can look nearly identical in height. This is a real, known limitation, not something hidden. Bringing this up yourself (before being asked) will make you look like you understand the method, not just memorized the slide.

---

## 5. Where "ground truth" comes from

Someone (Denniston/Fadili) manually looked at the point cloud and hand-labeled which points were really soil and which were really plant — a human-verified answer key. The CSF+HAG automated output is then compared against this to compute the accuracy/precision/recall numbers above.

This is the exact same idea as your own hand-labeled stem/leaf points in the random forest work — just one level earlier (soil vs. plant, instead of stem vs. leaf within the plant).

---

## 6. Questions to actually ask Denniston and Fadili

AI can explain the method, but only they know their own specific choices:

1. How was ground truth created — manually clicked in CloudCompare? How many points/files, roughly how long did it take?
2. Why 5cm DTM cells — did they test other cell sizes, or was it a reasonable starting guess?
3. What subsample size/rate did they use for the CSF step? Did changing it affect accuracy?
4. Do they have any in-progress fix for the small-plant precision problem (65%)? You'll likely get asked "what's next" — good to have an answer ready.
5. Can you get direct access to their notebook/script and watch it run once? Seeing it execute will cement your understanding far more than slides will.
6. Which files in `Soil data/` and `CSF+HAG method Segmented files/` are the FINAL correct versions vs. intermediate experiments — so you don't present outdated numbers.

---

## 7. Quick self-test (try explaining these out loud)

- Why can't you just run CSF on the whole 50M-point cloud directly?
- What does the DTM actually store, and how do empty cells get filled?
- What's the one-line formula for HAG?
- Why does the small-maize dataset have worse plant precision despite better overall accuracy?
- What's the difference between "accuracy" and "precision" in this context, and why do both numbers get reported separately for ground vs. plant?

If you can answer all five without looking back at this doc, you're ready.

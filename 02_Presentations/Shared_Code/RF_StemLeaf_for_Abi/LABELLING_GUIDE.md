# Labelling guide — stem vs leaf on the ground-removed clouds

Read this before you start clicking. Following the naming exactly means
the existing scripts pick your labels up with no code changes.

---

## 1. Which files to open

Label on the **ground-removed** clouds only:

```
Random forest 2/Ground removed downsampled/
    G-DRD01-230601.ply        5,129 points     (tiny seedlings)
    G-DRD02-230621.ply      207,301 points
    G-DRD03-230629.ply      436,221 points
    G-DRD04-230705.ply      252,121 points
    G-DRD05-230711.ply      306,007 points
```

Do **not** label on `Downsampled LAS files/` any more. Those still contain
soil, which is what made the stem bases impossible to see and caused the
last round of labels to be partly destroyed by ground removal.

---

## 2. Where to save, and what to call them

Save into `Random forest 2/Labelled dataset/` using **exactly** this pattern:

| Cloud you labelled | Save stem as | Save leaf as |
|---|---|---|
| G-DRD01-230601.ply | `P1-stem.ply` | `P1-leaf.ply` |
| G-DRD02-230621.ply | `P2-stem.ply` | `P2-leaf.ply` |
| G-DRD03-230629.ply | `P3-stem.ply` | `P3-leaf.ply` |
| G-DRD04-230705.ply | `P4-stem.ply` | `P4-leaf.ply` |
| G-DRD05-230711.ply | `P5-stem.ply` | `P5-leaf.ply` |

The `P1..P5` numbering is what the scripts look for. Keep it even though
the clouds are now `G-` prefixed.

Format: **ASCII PLY**. In CloudCompare's save dialog choose PLY, then
"ASCII" when it asks for the format. Binary PLY will not be read.

Delete the old label files first so nothing stale is left behind.

---

## 3. Where to spend your clicking time

The model already handles the easy parts. Extra labels there add almost
nothing. From the last run:

- leaf IoU **0.948** — upper canopy is basically solved
- stem IoU **0.856** — this is the weak class, and where labels pay off

**Priority order:**

1. **The leaf–stem junction.** The few centimetres where a leaf attaches to
   the stalk, and where the leaf sheath wraps around it. This is the single
   most valuable region — it's where nearly all remaining errors are, and
   the model currently has very little direct evidence about it.
2. **The stem itself**, top to bottom, including the parts partly hidden
   behind leaves. Stem was your thinnest class every round.
3. **Leaves that touch or merge with a neighbouring plant's leaves.** One of
   the stated goals of the project, and hard cases teach far more than easy
   ones.
4. Ordinary mid-canopy leaf, only to keep the classes from getting too
   unbalanced.

Do **not** spend long labelling clean, isolated upper leaves. Already solved.

---

## 4. How to label well

- **Label whole structures, not scattered points.** Select a continuous run
  of stem, or a whole leaf blade. The features describe each point's
  *neighbourhood*, so coherent regions teach clean patterns; isolated
  speckles teach noise.
- **Skip anything you are not sure about.** An unlabelled point costs you
  nothing. A wrongly labelled point actively teaches the model something
  false. If you cannot tell whether it's sheath or stalk, leave it out.
- **Aim for more stem than last time.** Previously stem was outnumbered by
  leaf roughly 1:3. Closer to 1:2 would be better. Rough target per file:
  8,000–15,000 stem points and 15,000–25,000 leaf points, but quality in
  the junction region matters more than raw count.
- **Cover several plants per file**, not just one. Different plants lean
  differently and are occluded differently; a model trained on one plant
  learns that plant.
- **Rotate the view while selecting.** A selection that looks clean from one
  angle often grabs points from a leaf behind the stem. Check from at least
  two angles before you export.

---

## 5. On G-DRD01 (230601)

Only 5,129 points, and the plants are seedlings a few centimetres tall.
Label it if you can, but do not force it — if the stems genuinely are not
resolvable at that stage, `P1-stem.ply` can be left out and the scripts
will simply skip that stage. That is what happened last time and it caused
no problems.

---

## 6. When you're done

```
cd "Random forest 2"
python Script/07_train_predict_groundremoved.py
```

That retrains on the new labels and predicts all five clouds into a fresh
`Output/attempt_NN__.../` folder. Nothing overwrites previous attempts.

The feature caches in `Output/_feature_cache/` stay valid — features depend
only on the point clouds, not on labels — so retraining will be fast.

Tell me when the labels are in and I can also set up a **hold-one-stage-out**
test: train on four growth stages and test on the fifth, which the model has
never seen. That is a much stronger result to show a supervisor than a random
train/test split.

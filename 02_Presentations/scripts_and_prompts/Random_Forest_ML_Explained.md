# Random Forest & Machine Learning — Explained From Zero
*For defending your project to your supervisor. Written so you can quote directly from it.*

---

## 1. What machine learning actually is

Normal programming: you write exact rules yourself ("if height > 2m, it's tall").
Machine learning: you don't write the rules. You give the computer many examples where you already know the correct answer, and it works out the rules itself by finding patterns in those examples. Then it applies what it learned to new data it's never seen.

---

## 2. Decision tree — the building block

A decision tree is a flowchart of yes/no questions ending in a guess:

```
Is verticality > 0.7?
  YES → Is linearity > 0.5?
           YES → "stem"
           NO  → "leaf"
  NO  → "leaf"
```

The tree learns WHICH questions to ask, and in what order, by looking at your hand-labelled training points and finding the question sequence that best separates stem from leaf.

**Weakness:** a single tree can memorize quirks of its specific training points rather than learning general rules — this is called overfitting.

---

## 3. Random Forest — why "forest," why "random"

Fix for overfitting: build hundreds of trees instead of one (your project uses 500). Make each tree slightly different by:
- giving it a random subset of the training points (this is called bagging / bootstrap aggregating)
- letting it consider only a random subset of features at each split

That's where "random" comes from. To classify a new point, all 500 trees vote independently and the majority wins. Because each tree's mistakes are somewhat random and different from the others, they cancel out when averaged — the forest is far more accurate and stable than any single tree.

**One-liner for your supervisor:** "It's not one model — it's 500 slightly different decision trees voting, and the majority vote is the final answer."

---

## 4. What Random Forest needs to work

1. **Features** — the descriptive numbers computed for every point (your 8: linearity, planarity, sphericity, curvature, verticality, height-above-ground, radial distance, density)
2. **Ground truth** — real, human-verified correct labels for a subset of points, which the trees learn their yes/no questions from

Without ground truth there is nothing to learn from — the model has no way to know what "correct" looks like.

---

## 5. Ground truth, plainly

The answer key — points you personally clicked and labelled by hand in CloudCompare. The model never sees your reasoning, only the coordinates and the label you assigned. It reverse-engineers rules that would have produced your labels.

---

## 6. How this helps your actual project

Manually labelling every point in a 35-million-point scan by hand would take forever. Instead: hand-label a few thousand points once, the forest learns the pattern, then it applies that pattern to every remaining point in seconds. You're automating the repetitive part of a task you already know how to do by hand.

---

## 7. Your labelling plan — does more data across growth stages help?

**Yes — and this is the single highest-leverage thing you can do.**

Right now your stem/leaf labels come from only 3 plants — the forest has only ever seen 3 real examples of "what a stem's geometry looks like." If those 3 plants are similar to each other, the forest learns a narrow rule that may fail on a plant with a thicker stem, different leaf angle, or different growth stage.

**Your plan** — 4 files, each a different growth stage, 3-4 plants labelled per file (≈12-16 plants total spanning early to late growth) — is the strongest version of this idea. Better than just labelling more plants from ONE growth stage, because:

A young plant's stem/leaves look geometrically different from a mature plant's (thinner, closer to the ground, different curvature). Training across multiple growth stages teaches the forest what a stem looks like across that whole range of variation, not just one snapshot in time.

This directly avoids the same failure mode you already saw in the soil segmentation results: a method tuned mostly on mature plants performed much worse on small plants it hadn't really seen (plant precision dropped to 65%). More varied, representative training data is consistently more valuable than tweaking settings.

**One-liner for your supervisor:** "More labelled plants across different growth stages teaches the model the full range of what a stem or leaf can look like, not just one narrow example — this is the standard way to improve generalization in ML."

---

## 8. Hyperparameters — what they are, and the ones in your project

A hyperparameter is a setting YOU choose before training starts — as opposed to something the model learns from the data itself.

| Hyperparameter | In your scripts | What it controls |
|---|---|---|
| `n_estimators` | 500 | Number of trees. More trees = steadier voting, more compute time. |
| `class_weight` | "balanced" | Makes the forest pay extra attention to the rarer class (stem is outnumbered by leaf) so it doesn't get lazy and just predict the majority class. |
| `max_depth` | (not set — unlimited) | How many yes/no questions deep one tree can go. Limiting this prevents a tree from memorizing noise. |
| `min_samples_leaf` | (default) | Smallest group of points a tree can make a final decision on. Raising it also fights overfitting. |

**If asked "what other hyperparameters exist":** max_depth and min_samples_leaf, both above — both control how much a single tree is allowed to overfit.

---

## 9. Your features — why these 8, and what else exists

Your 8 features are geometric shape descriptors computed from a point's 50 nearest neighbours. Stems and leaves genuinely differ on these:

- a stem is thin and line-like → high **linearity**, high **verticality**
- a leaf is flat and sheet-like → high **planarity**, low **verticality**
- **height-above-ground** and **radial distance** capture position, not shape, and also differ systematically between stem and leaf material
- **sphericity**, **curvature**, **density** round out the shape description

**Other features that exist, if asked "what else could we use":**
- **Color / RGB** — if the scanner captured it, leaves and stems sometimes differ visibly
- **Intensity / reflectance** — some laser scanners record how strongly a surface reflects the laser pulse, which can differ by material
- **Eigenentropy, omnivariance** — more advanced shape descriptors from the same eigenvalue decomposition already being computed, sometimes added for extra discriminative power
- **Local normal variation** — how much surface direction changes across a small neighbourhood, catching bends and joints

---

## 10. Other ML models — a fair comparison

| Model | Trade-off |
|---|---|
| **k-Nearest Neighbors** | Simple — classify a point by its nearest labelled neighbours. Slow at prediction time on huge clouds. |
| **Support Vector Machine (SVM)** | Draws a boundary between classes. Can work well, scales poorly to millions of points. |
| **Gradient Boosting (XGBoost / LightGBM)** | Builds trees one at a time, each correcting the last one's mistakes. Often slightly more accurate than Random Forest, more prone to overfitting, slower to tune. |
| **Deep Learning (e.g. PointNet++)** | Learns directly from raw coordinates, no hand-designed features needed. Can capture far more complex patterns, but needs a GPU, much more labelled data, and much longer training time. This is what Varun is exploring. |

**Honest answer for "why Random Forest and not deep learning":** Random Forest needs comparatively little labelled data, trains in seconds to minutes on a normal laptop with no GPU, and — importantly for a project you need to explain and defend — its decisions are interpretable. You can look at feature importance and see exactly that height-above-ground mattered most (0.30 importance in your results), whereas a neural network is much more of a black box. That's a legitimate engineering trade-off, not a lesser choice.

---

## 11. Quick self-test before your supervisor meeting

Try answering these out loud without looking back:

1. Why is it called a "forest," and why "random"?
2. What two things does Random Forest need to train?
3. Why would labelling plants across 4 growth stages help more than labelling more plants from just one stage?
4. Name two hyperparameters in your project and what they control.
5. Name one feature you're NOT currently using, and why it might help.
6. Why did you choose Random Forest over deep learning for this stage of the project?

If you can answer all six in your own words, you're ready.

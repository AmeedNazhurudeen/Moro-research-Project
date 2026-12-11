# Metrics explained - what each one measures and what every number on the slides means

Plain-English rule: every score here is a percentage where 100% = perfect. Always ask "what is being counted, and out of what?"

---
## 1. The four building blocks (for one class, e.g. "stem")

| Name | Meaning | Example (Test 1, stem) |
|---|---|---|
| TP (true positive) | truly stem, forest says stem | 6,588 |
| FN (false negative) | truly stem, forest says leaf (missed) | 168 |
| FP (false positive) | truly leaf, forest says stem (false alarm) | 863 |
| TN (true negative) | truly leaf, forest says leaf | 37,727 |

Total = 6,588 + 168 + 863 + 37,727 = **45,346 points** (the random 30% test set).
The confusion matrix on the slide is exactly these four numbers. Green boxes = correct, red boxes = mistakes.

---
## 2. The metrics

**Accuracy** = (TP + TN) / all points = (6,588 + 37,727) / 45,346 = **97.7%**
Share of all points labelled correctly. Weakness: leaf is ~85% of points, so a model that always says "leaf" already scores ~85%. That is why we do not rely on it. (Unseen-stage accuracy: 94.6%.)

**Precision (stem)** = TP / (TP + FP) = 6,588 / (6,588 + 863) = **88.4%**
"When the forest says stem, how often is it right?" Low precision = many false alarms.

**Recall (stem)** = TP / (TP + FN) = 6,588 / (6,588 + 168) = **97.5%**
"Of all real stem points, how many did it find?" Low recall = stems are missed.

**F1** = harmonic mean of precision and recall = 2PR / (P + R). Stem F1 here = **92.7%**. One number that is only high if both are high. (On the soil slides, F1 is reported: 97.96%.)

**IoU (overlap score, Jaccard)** = TP / (TP + FP + FN)
Stem IoU = 6,588 / (6,588 + 863 + 168) = **86.5%**. Leaf IoU = 37,727 / (37,727 + 168 + 863) = **97.3%**.
Points that are stem in both truth and prediction, divided by points that are stem in either. It punishes both missed points and false alarms, and ignores the huge pile of easy leaf points, so it is the honest score for the rare class.

**mIoU (overall score)** = average of stem IoU and leaf IoU = (86.5 + 97.3) / 2 = **91.9%**
Treats stem and leaf as equally important, even though stem is much rarer.

**Confidence** = share of the (neighbour-averaged) tree votes the winning class gets. Below **55%** the point is called **unsure**.

---
## 3. Slide by slide: Random Forest section

**Slide 1 - Random Forest (divider):** no metrics.

**Slide 2 - Stem or leaf**
- **436,221 points:** size of the 29 June scan after soil removal.
- **brown = stem 8.1% · green = leaf 89.4% · black = unsure 2.5%:** share of those points in each class. Stem is rare (about 1 point in 12), which is why accuracy alone would mislead.
- **500:** number of trees voting.
- **96 neighbours, 55%:** smoothing size and the unsure cutoff.
- **2, 3, 5 cm:** neighbourhood sizes used for the shape measurements.

**Slide 3 - Features, data and labels**
- **151,152 labelled points:** hand-labelled, 12.5% of the 1.2 million points in all five scans.
- **22,520 stem / 128,632 leaf:** the label counts; stem is about 15% of them, so it is weighted 3x.
- **46 features = 14 shape x 3 scales + 4 column.**

**Slide 4 - How good is the forest?**
- **Confusion matrix:** 6,588 stem found, 168 stem missed, 863 leaf wrongly called stem, 37,727 leaf found.
- **Test 1, random 30% of points - stem IoU 86.5%, mIoU 91.9%:** optimistic, because each test point sits millimetres from a training point on the same leaf.
- **Test 2, unseen growth stage - stem IoU 70.4%, mIoU 82.0%:** honest; trained on four stages, tested on the fifth. This is the number we trust. (Implied leaf IoU is about 93.6%, since mIoU is the average.)
- **Stem score by stage 69.7% · 78.2% · 63.3%:** Test 2 repeated on each stage with stems. The spread shows how much it depends on the plant size; 11 July (63.3%) is hardest.
- **Precision 88.4% / Recall 97.5%:** see above. The forest leans towards calling stem, so mistakes are mostly extra stem points near the junction.

**Slide 5 - Tuning and effect on plants**
- **Bars, stem IoU on an unseen stage:** blue = round 1 (about 30 settings), green = round 2.
- **53.6% to 62.6% (round 1), then 70.4% (round 2):** the gain from tuning, all measured on the unseen stage.
- **62.6% to 70.4% / 76.8% to 82.0%:** before and after, stem IoU and mIoU.
- **81.3% vs 57.1% (200-point neighbourhood):** random test went up, unseen test went down. This is overfitting: it memorises instead of learning. We rejected it.
- **21 to 19 plants:** two debris fragments stopped being counted as plants on the 29 June scan.

**Slide 6 - Full rows:** no new numbers. Colours: brown stem, green leaf, black unsure.

---
## 4. Metrics on the other slides in the deck

**Soil / plant (CSF + HAG)** - classes are ground and plant.
- **Overall accuracy 99.55% (large maize, 35.8M points, 159,826 errors); 99.75% (small maize, 22.5M points, 55,757 errors):** almost everything is correctly labelled, but most points are soil, so this is easy to get high.
- **Plant precision 96.14%, recall 99.85%, F1 97.96% (large maize):** plants are found almost completely, and few soil points are called plant.
- **Plant precision 65.36%, recall 91.76% (small maize):** small plants and soil sit at nearly the same height, so many soil points are called plant. Recall stays high because a low threshold keeps stems. Precision is the weak number, not recall.
- **Why overall accuracy stays high while precision is low:** soil points vastly outnumber plant points.

**Plant instances (stem-seeded geodesic):** counted in plants, not percentages. 19 plants on 29 June (15 on 21 June). 90% completed is task progress, not accuracy.

**Leaf segmentation** (computer-generated plants where every leaf is known; real field leaves are not yet labelled)
- **Matched IoU, per leaf:** each true leaf is matched to one predicted leaf and scored with IoU. Average: **0.96** for the best method vs **0.73** and **0.30** for the others. A leaf counts as found when IoU is at least 0.5.
- **Merged leaves 97 to 9 (48 test plants):** how many predicted leaves wrongly contain two real leaves.
- **Leaf points far from their own centre line: 20.4% to 4.6%:** on real plants, the share of leaf points more than 7 cm from the midrib of their own leaf. A high value signals merged leaves. This is a proxy, not accuracy.
- **Leaf length error 4.4% average, 87% of leaves within 10%:** how far the measured leaf length is from the true one.
- **Plants with 6-12 leaves: 77% vs 89%:** a crude sanity check (a mature maize plant has about 6 to 12 leaves). The new method loses this one; young wrapped leaves are ambiguous.

---
## 5. Cheat-sheet: how to say it in one line
- **Accuracy:** share of all points right (flattered by easy leaf points).
- **Precision:** when it says stem, how often it is right.
- **Recall:** of real stems, how many it finds.
- **IoU:** overlap of truth and prediction; punishes both kinds of mistakes.
- **mIoU:** average of stem and leaf IoU.
- **Random test vs unseen-stage test:** optimistic vs honest.

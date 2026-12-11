# Random Forest - possible jury questions and answers

Key numbers to remember: 151,152 labelled points (22,520 stem / 128,632 leaf), 5 scans, 46 features, 500 trees.
Honest test (unseen growth stage): stem IoU 70.4%, mIoU 82.0%. Random 30%: 86.5% / 91.9%.
Confusion (random 30%, 45,346 pts): 6,588 stem found, 168 missed, 863 leaf called stem, 37,727 leaf found. Precision 88.4%, recall 97.5%.

---
## A. The basics

**1. What is a random forest?**
Many simple decision trees. Each asks yes/no questions about the shape around a point and votes stem or leaf. The majority wins; the share of votes is the confidence.

**2. Why a random forest and not something else?**
Small labelled set, trains in minutes on a CPU, handles many features, hard to over-fit with enough trees, and I can explain its decisions. Deep networks need far more labelled clouds and a GPU.

**3. Why do you need stem vs leaf at all?**
Stem points are the anchor for the next steps: they seed the plant instances, and the stalk axis is where leaf bases and leaf distances start. Better stem labels mean better plants and better leaves.

**4. What is the input and output?**
Input: the soil-free point cloud (CSF + HAG already applied). Output: every point labelled stem, leaf, or unsure.

---
## B. Data and labels

**5. How did you get labels?**
By hand in CloudCompare: I cut out stem points and leaf points on the soil-free clouds, 151,152 points in total across 5 growth stages.

**6. Isn't 151,152 small? Your scan has 436,221 points.**
151,152 is labelled points across all 5 scans, about 12.5% of the 1.2 million points in them. The rest are predicted. Labelling everything by hand is exactly what the model avoids.

**7. Is the data balanced?**
No. Leaf is about 85% of labels (128,632 vs 22,520 stem). I weight stem 3 times higher in training so the forest does not ignore it.

**8. Why does the first scan have no stem?**
On 1 June the plants are so small that nothing could be marked as stem, so it is all leaf. It is in the training set as leaf only.

**9. Could labelling mistakes affect results?**
Yes. The junction between leaf sheath and stalk is ambiguous even for a human, so labels there are noisy. That is also where most errors happen.

---
## C. Features

**10. What are the 46 features?**
14 shape measurements (linearity, planarity, sphericity, curvature, verticality, anisotropy, eigenentropy, omnivariance, sum of eigenvalues, z-range, z-std, height above ground, radial distance, density) at 3 neighbourhood sizes (20, 50, 100 points, about 2, 3, 5 cm) = 42, plus 4 column features = 46.

**11. What do linearity and planarity mean?**
They come from the eigenvalues of the points around a point. A stem is line-like (high linearity); a leaf is flat (high planarity).

**12. What are the column features?**
The 15 cm wide vertical stack of points around each point: relative height in the column, distance to the column's stem axis (its low points), the column's height range, and a density ratio. They help because stems are low and central in their column.

**13. Why three scales?**
Small scales see fine detail, large scales are robust to noise. Mixing 20/50/100 was better than any single one in my tuning.

**14. Do features need labels or plant instances?**
No. They are computed from the point cloud only.

---
## D. Model and tuning

**15. What are the settings?**
RandomForest, 500 trees, max depth 20, min 4 samples per leaf, log2 features per split, stem class weight 3:1.

**16. Why 500 trees?**
More trees stabilise the vote; beyond a few hundred the gain is tiny and training just gets slower.

**17. What is the smoothing step and why?**
The forest judges each point alone, so it can leave a single stem point inside a leaf. I average class probabilities over the 96 nearest neighbours (2 rounds), which removes that speckle but keeps real boundaries.

**18. What does the 55% mean?**
If the winning class has less than 55% of the averaged vote, the point is called unsure instead of being forced into a class. About 2.5% of points end up unsure.

**19. Did you use ExtraTrees?**
In round 1 of tuning. In round 2 I went back to a RandomForest once the column features were in, because it scored better on the unseen stage. The saved model is a RandomForest (the file name still says "et").

**20. How did you tune?**
About 30 settings in two rounds, always scored on the unseen growth stage, never on the random split. Round 1: 53.6% to 62.6% stem IoU. Round 2 (column features, RandomForest, 2 smoothing rounds, removing stem blobs under 150 points): 70.4%.

**21. Anything that failed?**
A 200-point neighbourhood: random test 81.3%, unseen test 57.1%. It memorised instead of learning, so I rejected it.

---
## E. Evaluation

**22. What is IoU?**
Overlap divided by union: points that are stem in both truth and prediction, divided by points that are stem in either. 100% is perfect. mIoU is the average of the stem and leaf scores.

**23. Why not just report accuracy?**
Leaf is so dominant that always saying "leaf" scores about 85%. IoU on the stem class shows what we actually care about. (Accuracy is 94.6% on the unseen stage, 97.7% on the random split.)

**24. Why two tests?**
The random 30% test is standard but optimistic: a test point sits millimetres from a training point. Leave-one-stage-out trains on 4 stages and tests on the fifth, which is what a new scan date looks like. I tune and report on that one.

**25. Per stage, what are the stem scores?**
69.7%, 78.2% and 63.3% on the three stages with stems. Stage 5 (11 July) is the hardest: taller, denser plants.

**26. Is 70% good enough?**
For the next step, yes: it only needs the stem core to seed the plants. But it is the weakest link, and more labels at the junction are the next gain.

**27. Explain precision and recall.**
Precision 88.4%: of points called stem, 88.4% really are stem. Recall 97.5%: of real stem points, 97.5% are found. The forest errs on the side of calling stem, so the error is mostly extra stem points at the junction.

**28. Where does it fail?**
At the leaf-sheath / stalk junction, at the very base near the soil, and on dense mature plants where leaves wrap the stalk.

**29. Did you check the effect downstream?**
Yes: with the improved model, two debris fragments stopped being counted as plants (21 became 19 on 29 June).

---
## F. Limits and generalisation

**30. Will it work on other crops or fields?**
Not tested. It was trained and tested on one maize field, 5 dates. A new crop or sensor needs new labels.

**31. Only 5 labelled scans: is that enough?**
For this field, it gives a usable result, but the unseen-stage drop (86.5% to 70.4%) shows more data would help. More labels at the junction is the next step.

**32. Isn't the unseen-stage test still from the same field?**
Yes. It tests a new growth stage, not a new field or sensor, so true generalisation is untested.

**33. Why not deep learning (PointNet++, etc.)?**
It needs many more labelled clouds and a GPU. With 5 scans, it would likely over-fit. I did try PointNet++ for semantic segmentation last semester; a random forest on hand-designed shape features is simpler and explainable here. Once more labels exist, a learned method becomes worth trying.

**34. Why not purely geometric rules (like Deniston's script)?**
Rules with fixed thresholds work on a single plant. The forest learns the thresholds from labels and handles the whole row, so it is a better fit for scans across dates.

**35. How does this link to leaf segmentation?**
Leaf segmentation runs only on points labelled leaf, and uses the stem points for the stalk axis. A wrong stem label shows up as a chunk of stalk inside a leaf, which is why step 5 has a clean-up that moves such points back to stem.

**36. What would you improve with more time?**
More hand-labelled stem points at the leaf-sheath junction, labelled leaves for real leaf accuracy, and testing on other dates or crops.

---
## G. Tricky questions

**37. "Your honest score is 70%. Why present 86.5% at all?"**
Because it is the standard number and comparable to other work. I show it next to the honest one so the gap is visible.

**38. "Did you tune on the test data?"**
Tuning was done on leave-one-stage-out scores, so the unseen stage did influence choices. A fully clean test would need a held-out scan not used in tuning. That is a fair limit, and more labelled scans would fix it.

**39. "What does 'unsure' do to your results?"**
Unsure points (about 2.5%) are not forced into either class. Downstream steps treat them carefully; they are mostly at junctions and noisy areas.

**40. "Is the model overfitting?"**
The gap between random and unseen-stage scores shows some. Limiting depth, requiring 4 samples per leaf and rejecting the 200-point neighbourhood were all to reduce it.

---
## H. Features in more detail

**41. What is a "neighbourhood" and what is k?**
For each point I take its k closest points. k = 20, 50 and 100 give three sizes, with a real reach of about 1 cm up to about 3.5 cm. Small k sees fine detail but is noisy; big k sees more context but is blurrier.

**42. What are L1, L2, L3?**
The spread of the neighbours along three directions, sorted big to small. One big spread = a line (stem). Two big and one tiny = a flat sheet (leaf). Three similar = a blob (junction or noise). Linearity, planarity, sphericity and the other shape features are different ratios of these three numbers.

**43. Why do some features repeat across the three scales?**
Height above ground and radial distance do not depend on k, so they come out identical at every scale. It does not hurt a random forest, but it means the real number of distinct features is a bit lower than 46.

**44. Which features matter most?**
See the feature importance figure in `results/figures` (the forest reports it). The column features gave the biggest single jump in tuning (about +5.4 points of stem IoU on the unseen stage).

**45. What is a column, in one sentence?**
The 15 cm wide vertical stack of points around a point; stem points sit low and on its axis, leaf points sit higher and off to the side.

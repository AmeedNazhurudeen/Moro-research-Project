# Prompt for generating a "Random Forest Method" slide image

Paste everything below into ChatGPT (or another image generator) as one message.

---

Create a single presentation slide image, landscape 16:9, in the visual style of an academic/technical project slide (like a university research team's methodology slide). Match this exact layout style:

**Overall layout:**
- A solid dark navy blue header band across the top (~15% of slide height), with a bold, large white/light-gray title in a serif font: "Random Forest Method — Step Explanation"
- Below the header, a white background with 5 vertical rounded-rectangle cards arranged left to right, evenly spaced, each with a thin light-blue border and rounded corners
- Each card has, from top to bottom: a small numbered circular badge (navy blue circle, white number) next to a bold black step title; a small illustrative diagram/icon in the middle; then 2-3 short bullet points of body text below the diagram
- Keep a lot of white space, clean minimal academic style, no clutter, no drop shadows, no gradients
- Small page number "1" in the bottom right corner (optional)

**The 5 cards, left to right, with exact content:**

**Card 1 — "Feature Engineering"**
Diagram: a scattered cloud of small gray dots (representing a 3D point cloud of a plant), with one point highlighted in red/orange at the center, surrounded by a dashed circle showing its "neighborhood," with a small label reading "k = 50 nearest neighbours"
Bullets:
- For every point, look at its 50 nearest neighbours
- Compute 8 shape numbers: linearity, planarity, sphericity, curvature, verticality, height-above-ground, radial distance, density
- Turns a raw (x,y,z) point into a description a model can learn from

**Card 2 — "Train Random Forest"**
Diagram: 3 simple small tree/flowchart icons side by side (like tiny decision trees made of branching lines), each with a colored dot below it (green, green, brown) representing a vote, with arrows pointing down into a dark green box labeled "500 trees vote — majority = leaf"
Bullets:
- 500 decision trees, each trained on a random slice of the hand-labelled points
- Trees learn simple yes/no rules on the 8 features
- Every tree votes stem / leaf / ground; majority wins

**Card 3 — "Held-Out Evaluation"**
Diagram: a small 3x3 confusion matrix / heatmap grid, rows and columns labeled "stem, leaf, ground" for both "predicted" and "truth", with these exact numbers filled in:
- row stem: 219, 8, 0
- row leaf: 5, 1067, 0
- row ground: 0, 1, 1799
(diagonal cells shaded darker green, off-diagonal cells light red/pink)
Below the grid, bold text: "99.55% held-out accuracy"
Bullets:
- 30% of hand-labelled points hidden from training
- Model predicts on those hidden points only
- 99.55% accuracy, mean IoU 0.977 — scored honestly, not circularly

**Card 4 — "Predict Full Row"**
Diagram: a small horizontal bar chart with 4 bars labeled stem, leaf, ground, unknown, with these exact values:
- stem: 2.3% (short brown bar)
- leaf: 9.5% (short green bar)
- ground: 36.4% (medium purple bar)
- unknown: 51.9% (longest gray bar)
Caption underneath: "1.68M points, full row"
Bullets:
- Same trained forest applied to every point in the row
- Below 60% vote confidence → labelled "unknown", not guessed
- Works on new, never-before-seen scan dates too

**Card 5 — "Coloured Output"**
Diagram: 3 small plant silhouettes made of scattered colored dots — each plant has a brown vertical cluster of dots at its base/stem, a green cloud of dots above representing leaves, and a few purple dots scattered at the very bottom representing ground — sitting on a thin tan/beige horizontal line representing soil
Bullets:
- Brown = stem, green = leaf, purple = ground, black = unknown
- Exported as a coloured point cloud (.ply)
- Ready to open in CloudCompare for inspection or trait analysis

**Color palette:** navy blue (#1B3A5C) for header and number badges, forest green (#2C5F2D) for correct/positive elements, brown (#96522A) for stem, bright green (#3C9628) for leaf, purple (#9B59B6) for ground, gray (#8A8A8A) for unknown, light blue (#9FB8D9) for card borders, dark gray/black for body text.

**Font style:** bold serif font for the main title (like Cambria or Times), clean sans-serif (like Calibri or Arial) for card titles and body text.

---

## Background context (for your own understanding, not needed in the image prompt)

This slide explains a **Random Forest** machine learning pipeline built for classifying points in a 3D laser-scanned point cloud of a maize crop row into **stem**, **leaf**, or **ground**.

1. **Feature Engineering** — every point is described using 8 geometric numbers computed from its 50 nearest neighbors (linearity, planarity, sphericity, curvature, verticality, height-above-ground, radial distance, density).
2. **Train Random Forest** — 500 decision trees are trained on hand-labelled example points (773 stem, 3,571 leaf, plus 6,000 auto-sampled ground points). Each tree votes; the majority vote becomes the prediction.
3. **Held-Out Evaluation** — 30% of the hand-labelled points were hidden during training, then used to test the model honestly. Result: 99.55% accuracy, mean IoU (Intersection over Union) of 0.977 — a near-perfect overlap score.
4. **Predict Full Row** — the trained model was applied to the entire crop row (1.68 million points). Any point where the trees' votes weren't at least 60% in agreement was marked "unknown" instead of being force-guessed.
5. **Coloured Output** — the final result is a point cloud colored by predicted class (brown=stem, green=leaf, purple=ground, black=unknown), ready to inspect in CloudCompare.

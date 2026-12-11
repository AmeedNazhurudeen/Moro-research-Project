# Talk script — Slides 7–10 (~2 minutes)

## Full script (read straight through)

Like the soil segmentation team, we start with the downsampled scan before anything else. From here, this is how we actually separate ground from plant.

This is the real downsampled scan of 230621 — 1.68 million points, one colour, because ground and plant currently look identical to the sensor. To find the ground, we run the Cloth Simulation Filter. First, the whole cloud is flipped upside down, so the open ground becomes the highest surface and the canopy hangs below it. Then we drop a stiff, taut cloth on top. Because it's rigid, it catches on the ground ridge and can't sink into the leaves — wherever it settles is our estimate of the real ground.

Once the cloth settles, we turn its shape into an actual height model. The ground is gridded into 10-centimetre cells, each storing the median height inside it. Under dense canopy, some cells never get a ground point, so we fill those gaps from their 8 nearest real neighbours. Finally, every point is cut by its height above this model — below 3 centimetres is soil, and it's dropped. On this scan, that's 87.6% of points removed, leaving 207,301 real plant points behind.

For large, well-grown plants this separation is very clean. Tall stalks sit clearly above the ground reference, giving us 96.1% precision and 99.9% recall on plant points — a 98% F1 score.

But tuning for cleaner soil removal has a real cost. Our chosen setting keeps 92% of real stem points but lets in more soil; the tuned version removes more soil but also cuts real stem geometry we need later. We deliberately keep the noisier version — leftover soil can still be filtered out later during plant-instance segmentation, but a stem point thrown away here is gone for good.

---

## Slide-by-slide timing (≈296 words, ~2:00 at a steady pace)

**Opening bridge — ~10s**
Like the soil segmentation team, we start with the downsampled scan before anything else. From here, this is how we actually separate ground from plant.

**Slide 7 — CSF & HAG Method (steps 1–3) — ~35s**
Raw scan → flip upside down → drop the stiff cloth. Ends on: cloth settles on the ridge, above the canopy.

**Slide 8 — From cloth to ground height (steps 4–6) — ~35s**
Grid into 10cm cells → fill gaps with kNN → cut by height above ground. Ends on: 87.6% removed, 207,301 plant points kept.

**Slide 9 — Large maize separates cleanly — ~20s**
96.1% precision, 99.9% recall, 98% F1 on large plants.

**Slide 10 — Why we preserve stems first — ~20s**
Chosen (recall-oriented) vs tuned (cleaner but incomplete) — why the noisier setting is the right call.

---

*Note: while pulling these pages, I noticed the footer number on the "From cloth to ground height" slide still reads "10" even though it now sits at position 8 in the deck (a leftover from before slides 9–10 were inserted). Worth a quick fix if you want the footers to match the real page order — say the word and I'll correct it.*

# Talk script — Soil Segmentation (~2:30)

Slides 6–9 of Sem02_RP03_Final_submission.pdf. One block per slide — say the text, then click next. Written in plain language so a general audience can follow, with the real numbers kept in.

---

## Slide 6 — Soil Segmentation (~20s)

Before we can measure anything about these plants, the scanner hands us a problem: soil, stalks and leaves all come back as one mixed cloud of points. This section shows how we pull them apart — using the Cloth Simulation Filter and a height cut — so what's left is pure plant.

---

## Slide 7 — CSF & HAG Method (~50s)

Here's the raw scan — 1.68 million points, one colour, because right now the sensor can't tell soil from stem. So how do we find the ground in something this messy? The trick is almost physical: we flip the whole cloud upside down. The ground, which was the lowest surface, becomes the highest one, and the plants hang below it like roots. Then we drop a virtual cloth on top and let it fall under gravity. We make it stiff, so it can't sag down between every plant and touch the leaves — instead it bridges across the gaps and settles on the real ground. Wherever it lands is our first estimate of ground.

---

## Slide 8 — From cloth to ground height (~50s)

But one flat "ground level" isn't enough, because this field is unevenly tilled — some soil sits higher than others. So we turn the cloth's shape into a real height map, ten centimetres at a time, each cell recording the ground height there. Dense canopy blocks the cloth from reaching true ground in about a third of the field, so those gaps borrow a height from their nearest real neighbours instead of being left blank. Once the map is complete, every point is tested against it: how far above the ground is it? Below three centimetres, it's soil, and it's removed. On this scan, that's 87.6% of all points gone, leaving 207,301 points that are genuinely plant.

---

## Slide 9 — Output – Soil Segmentation (~25s)

And the results change with plant size. On large maize, the stalks stand clearly above the ground, giving us 96% precision and almost 100% recall. On small, young maize, barely taller than the soil, we deliberately favour recall instead — because losing a real plant point here is permanent, while extra soil noise can still be cleaned up later.

---

Total ≈ 360 words, ~2:30 at a clear, unhurried pace.

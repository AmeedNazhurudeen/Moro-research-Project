# 3D animation prompts — core methods (for AI video tools)

Pulled from your redesigned deck: four methods actually need a "how it works" visual — soil segmentation (CSF), plant instance segmentation, stem/leaf identification, and skeleton + tree graph extraction. Below is one ready-to-paste prompt per method, a one-line narration to pair with it, and a free-tool shortlist.

**Honest caveat first:** general text-to-video AI (Runway, Pika, Kling, Viggle, Sora-style tools) is built for cinematic/creative motion, not literal scientific accuracy. It will not correctly simulate "1.68 million points" or real cloth physics — it'll approximate the *idea* of your method, not reproduce it. Treat these as a stylized conceptual intro/transition shot, not a substitute for the real point-cloud renders you already built. Given your supervisor already flagged "AI-generated" content once, label any of these clearly as "conceptual illustration" if they go in the deck.

---

## Free tools worth trying

- **Viggle AI** — free daily credits, strong for turning a still image/diagram into motion. Good if you want to animate an existing slide graphic rather than generate from scratch.
- **JAI Portal** — 10 free credits, no card required, actual text-to-3D model output (FBX). Better if you want a real 3D object you can then animate yourself.
- **TensorPix** — free tier, text/image-to-2D-or-3D animation, simplest to start with.
- **Runway (Gen-3/4)** — free sign-up credits (no card), the most creative control of the free options, good prompt adherence.
- **Kling AI / Pika** — usually offer free daily/trial generations; similar quality tier to Runway.
- **Spline** — the 3D *editor* itself is free (browser-based); its AI text-to-3D add-on is paid. If you want precise, hand-built shapes (a grid, a cloth mesh, a graph) rather than AI-guessed geometry, Spline's free manual tools are more reliable than any AI generator for this kind of technical content.

If accuracy matters more than polish for the actual defense, I can also generate a genuinely real animation from your project's own data (the flip → cloth → cut sequence, frame by frame, from the real 230621 point cloud) using Python — no AI video tool needed, and it would be provably accurate rather than AI-approximated. Just say the word.

---

## 1. Soil segmentation — Cloth Simulation Filter

**Prompt:**
> Minimalist 3D scientific data visualization, dark navy background. A dense cloud of small glowing blue points forms rows of tall branching plant shapes rising from a flat ground plane. The entire point cloud smoothly flips upside-down as the camera slowly orbits. A semi-transparent white mesh, like a taut cloth, descends from above and drapes over the now-inverted ground ridge, settling and staying clearly above a cluster of thin branching point structures hanging beneath it. Clean technical rendering style, soft blue and orange rim lighting, slow smooth camera pan, no text overlays, 8 seconds.

**Pair with:** "To separate soil from plant, we flip the whole point cloud upside down, then drop a stiff virtual cloth onto it — it catches on the ground and can't reach the canopy hanging below."

## 2. Plant instance segmentation

**Prompt:**
> 3D scientific data visualization, dark background. A row of separate branching point-cloud plant clusters stands evenly spaced, each made of fine glowing particles. One point at the base of each cluster lights up bright blue as a seed. Thin lines of light spread outward from each seed through its own particle cluster until every particle in that plant glows a distinct soft colour, while particles between plants stay dim grey and unconnected. Camera slowly orbits around the row. Clean minimal scientific rendering, soft glow, no text overlays, 8 seconds.

**Pair with:** "Each plant's stem becomes a seed, and height spreads outward along the point cloud itself — not straight-line distance — so a leaf always finds its own stalk before reaching a neighbour."

## 3. Stem / leaf identification

**Prompt:**
> 3D scientific data visualization, dark background. A single glowing point cloud shaped like a corn plant floats and slowly rotates in place. Small measurement arrows briefly appear near a few points — one vertical arrow, one flat plane icon — then fade. A colour wave sweeps upward from the base: points near the plant's central vertical axis turn warm brown, while flatter, outer points turn green, as if being sorted point by point. Clean scientific rendering, soft rim lighting, no text overlays, 8 seconds.

**Pair with:** "Each point is judged by its local shape — how vertical, how linear, how flat, and how far from the stem's centre it sits — to decide whether it's stem or leaf."

## 4. Skeleton extraction & tree graph

**Prompt:**
> 3D scientific data visualization, dark background. A dense green point cloud shaped like a leaf and a brown point cloud shaped like a stem contract smoothly inward, like a swarm of fireflies pulling into a single thin glowing line, until only a clean curved centerline remains for the stem and one for each leaf. Small glowing spheres then appear at the points where leaf lines meet the stem line, with thin bright edges connecting them into a simple tree-like graph. Camera slowly pulls back to reveal the whole glowing skeleton. Clean minimal scientific rendering, no text overlays, 10 seconds.

**Pair with:** "The thick point cloud contracts down to one skeleton line for the stem and each leaf. Where they meet becomes a node, and the connections between nodes form the tree graph we measure from."

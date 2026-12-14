# 🌽 MoRo · Plant-Scale Phenotyping from 3D Field Point Clouds

**From a robot's laser scan of a maize row to plants, leaves, traits and growth.**
University of Bonn · PhenoRob research project RP-02 · Project 20 · 2026

![Scan dates](https://img.shields.io/badge/scan%20dates-5-2f8f4e)
![Crop](https://img.shields.io/badge/crop-maize-f2b705)
![Python](https://img.shields.io/badge/python-3.12-336699)
![App](https://img.shields.io/badge/app-desktop%20GUI-8e44ad)

<p align="center">
  <img src="https://raw.githubusercontent.com/AmeedNazhurudeen/Ameed_plant_phenotyping/HEAD/media/hero_pipeline.gif" width="100%" alt="One maize row passing from raw scan to soil removal, stem and leaf, single plants and single leaves">
</p>

## 👥 Who did what

| Member | Main contributions | Code |
|---|---|---|
| **Deniston Antony** | 🖥️ App and GUI · full pipeline · soil removal · structure and leaf traits · leaf segmentation · time series and leaf IDs · ground truth | [`Deniston_code`](../../tree/Deniston_code/maize_pipeline_for_sharing) |
| **Abdulla Fadly** | Plant and shoot segmentation · soil / plant tuning | [`fadly`](../../tree/fadly/Src/geometry_segmentation) |
| **Ameed Nazhurudeen Sheik Ali** | Random Forest stem / leaf · tip tracing · template matching | [`AMEED`](../../tree/AMEED/01_RF_Pipeline) |
| **Abirami Selvakumar** | Skeletons, leaf measurements and growth | [`Abirami`](../../tree/Abirami/Src) |
| **Varun Teja** | Plant instances, plant base detection, occlusion handling (from the project plan) | no branch yet |

**Supervisors:** Annika Tobies · Meltem Cantürk · Prof. Lasse Klingbeil

---

## 🗺️ Method timeline

```mermaid
flowchart TD
    A["1 · Soil removal<br/>CSF + height above ground<br/><b>Deniston · Fadly</b>"]
    B["2 · Stem or leaf<br/>Random Forest<br/><b>Ameed</b>"]
    C["3 · Single plants<br/>geometry from the plant bases<br/><b>Fadly</b>"]
    D["4 · Single leaves<br/>DBSCAN · tip tracing<br/><b>Deniston · Abirami · Ameed</b>"]
    E["5 · Structure and leaf traits<br/><b>Deniston · Abirami</b>"]
    F["6 · Hidden leaves<br/>template matching<br/><b>Ameed</b>"]
    G["7 · Time series<br/>same plant, same leaf<br/><b>Deniston · Abirami</b>"]
    H["8 · App and GUI<br/><b>Deniston</b>"]
    A --> B --> C --> D --> E --> F --> G --> H
    classDef s fill:#eef3f8,stroke:#336699,color:#173f70
    class A,B,C,D,E,F,G,H s
```

[1 Soil](#1--soil-removal-csf) · [2 Random Forest](#2--stem-or-leaf-random-forest) · [3 Plants](#3--single-plants) · [4 Leaves](#4--single-leaves) · [5 Traits](#5--structure-and-leaf-traits) · [6 Templates](#6--template-matching) · [7 Time series](#7--time-series) · [8 App](#8--app-and-gui)

---

## 1 · Soil removal (CSF)

**By Deniston and Fadly**

A virtual cloth is dropped onto the flipped scan and settles on the ground (**Cloth Simulation Filter**). Height above that ground then separates soil from plants.

```
raw scan  →  CSF ground model  →  height above ground  →  plants only
```

📂 [soil segmentation code](../../tree/Deniston_code/maize_pipeline_for_sharing/maize_soil_segmentation_main)

## 2 · Stem or leaf (Random Forest)

**By Ameed**

Each point gets **46 numbers**: 42 describe the shape around it (line, sheet or lump) and 4 say where it sits in its plant. **500 trees** vote.

| Test on a scan date the model never saw | Score |
|---|---:|
| Stem IoU | **0.70** |
| Mean IoU (stem and leaf) | **0.82** |

<img src="../../blob/AMEED/01_RF_Pipeline/results/figures/junction_before_after.png?raw=true" width="80%" alt="Fewer unsure points where leaf meets stem after adding junction labels">

📂 [code and notes](../../tree/AMEED/01_RF_Pipeline)

## 3 · Single plants

**By Fadly** · used inside Deniston's pipeline

Plants are grouped from their **bases** at the row, then each point follows a route through nearby points to its plant. Geometry only, no trained model.

| Labelled 21 June scan | Mean IoU |
|---|---:|
| Whole plants | **94.2 %** |
| Shoots | **59.6 %** |

<sub>Settings were chosen on this same scan, so expect lower numbers on new data.</sub>

📂 [geometry segmentation](../../tree/fadly/Src/geometry_segmentation)

## 4 · Single leaves

**By Deniston, Abirami and Ameed**

| Method | By | Idea |
|---|---|---|
| Adaptive **DBSCAN** + angle split + leaf check | Deniston | Group nearby points, split wide groups, merge pieces |
| Adaptive **DBSCAN** | Abirami | Group nearby points, separate close leaves by angle |
| **Tip tracing** | Ameed | Find each leaf tip, walk back to the stem, fill the leaf |

<p align="center">
  <img src="docs/media/tip_tracing.gif" width="90%" alt="Tip tracing on one real plant: walk from the stem, find tips, trace back, fill and number the leaves">
</p>

Tip tracing reached **85 %** average overlap on 43 hand-cut leaves. It has **not yet been compared** with the DBSCAN methods on the same leaves.

## 5 · Structure and leaf traits

**By Deniston and Abirami**

```mermaid
flowchart LR
    A["Stem points"] --> B["Stem centreline<br/>Laplacian contraction"]
    B --> C["Leaf junctions"]
    C --> D["Midrib<br/>shortest path to the tip"]
    D --> E["📏 length · width · area · angle"]
    B --> F["📐 plant height · stem radius · leaf count"]
```

📂 [Deniston's pipeline](../../tree/Deniston_code/maize_pipeline_for_sharing/pipeline) · [Abirami's skeleton code](../../tree/Abirami/Src) · 📄 [settings, step by step](../../blob/Deniston_code/maize_pipeline_for_sharing/docs/pipeline_flow_and_settings.pdf)

<img src="../../blob/Deniston_code/maize_pipeline_for_sharing/assets/gt_sample.png?raw=true" width="55%" alt="Ground truth sample: one plant with one label per organ">

## 6 · Template matching

**By Ameed** · early test

A hidden leaf measures too short. A **template**, the median width shape of complete leaves from other dates, is stretched over the visible part to estimate the full length. It is geometric, not a trained model.

<img src="docs/media/template_matching.png" width="90%" alt="Visible part of a leaf in green, template in blue, with seen, estimated and true length">

| Tip hidden | Measure what is seen | Guess usual length | Template |
|---|---:|---:|---:|
| 20 % | 12.2 cm | 14.5 cm | 18.1 cm |
| 40 % | 22.4 cm | 18.0 cm | 21.2 cm |
| 60 % | 31.7 cm | 18.4 cm | **16.7 cm** |

<sub>Average length error on 50 hand-cut leaves. The template is best only when most of the leaf is hidden.</sub>

## 7 · Time series

**By Deniston and Abirami**

All dates are aligned, then clusters, plants, stems and leaves are matched to 29 June. A plant keeps one name and a leaf keeps a leaf ID. These IDs are not yet fully validated.

<p align="center">
  <img src="../../blob/Deniston_code/maize_pipeline_for_sharing/docs/alignment_report/figures/fig10_same_plant_over_time.png?raw=true" width="90%" alt="One plant followed over four scan dates">
</p>

**Growth of 14 plants** (Abirami)

<p align="center">
  <img src="../../blob/Abirami/results/images/growth_analysis/growth_dashboard.png?raw=true" width="75%" alt="Stem length, total leaf length, leaf count and leaf angle over 40 days">
</p>

## 8 · App and GUI

**By Deniston**

One desktop app runs the whole pipeline and shows every step.

| In the app | What you can do |
|---|---|
| ⚙️ Setup | add scans and start a run |
| 🔍 Step viewer | look at soil removal, plants, structure and cross-date matching |
| 🧊 3D views | linked views of one plant on all dates, leaves coloured by ID |
| ✅ Ground-truth check | compare a run with hand-labelled plants |
| 📄 Reports | HTML and PDF reports of each run |

```bash
git clone https://github.com/AmeedNazhurudeen/Moro-research-Project.git
cd Moro-research-Project
git switch Deniston_code
cd maize_pipeline_for_sharing
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python plant_structure_to_leaf.py
```

Put the scans in `plant_structure_to_leaf_datasets/`. Full guide: [HOW_TO_RUN.md](../../blob/Deniston_code/maize_pipeline_for_sharing/HOW_TO_RUN.md)

---

## 🗂 Data

Five scan dates in 2023: **1 June, 21 June, 29 June, 5 July, 11 July** (MuST-C field scans, PhenoRob). The raw `.las` scans are **not** in this repository.

## 🎯 Next

- [ ] Compare DBSCAN and tip tracing on the same leaves
- [ ] Test on a scan date that was not used for settings
- [ ] Improve template matching
- [ ] Validate leaf IDs across dates
- [ ] Merge all branches into one pipeline

## 📚 References

* Y. L. Chong *et al.*, "The Multi-Sensor and Multi-Temporal Dataset of Multiple Crops for In-Field Phenotyping and Monitoring", *Scientific Data* 13:17, 2026. [doi:10.1038/s41597-025-06462-y](https://doi.org/10.1038/s41597-025-06462-y)
* F. Esser *et al.*, "Field Robot for High-Throughput and High-Resolution 3D Plant Phenotyping", *IEEE Robotics & Automation Magazine* 30(4), 2023. [doi:10.1109/MRA.2023.3321402](https://doi.org/10.1109/MRA.2023.3321402)
* W. Zhang *et al.*, "An Easy-to-Use Airborne LiDAR Data Filtering Method Based on Cloth Simulation", *Remote Sensing* 8(6):501, 2016.

<sub>Scores come from different tests on different data; do not rank methods with them. Page drafted with AI assistance from each branch's code and notes; please correct anything about your own part.</sub>

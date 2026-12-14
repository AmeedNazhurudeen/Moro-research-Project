# 🌽 MoRo · Plant-Scale Phenotyping from 3D Field Point Clouds

**From a robot's laser scan of a maize row to plants, stems, leaves and growth.**
University of Bonn · PhenoRob research project RP-02 · Project 20 · 2026

![Scan dates](https://img.shields.io/badge/scan%20dates-5-2f8f4e)
![Crop](https://img.shields.io/badge/crop-maize-f2b705)
![Python](https://img.shields.io/badge/python-3.12-336699)
![Data](https://img.shields.io/badge/point%20clouds-not%20in%20repo-lightgrey)

<p align="center">
  <img src="https://raw.githubusercontent.com/AmeedNazhurudeen/Ameed_plant_phenotyping/HEAD/media/hero_pipeline.gif" width="100%" alt="One maize row passing from raw scan to soil removal, stem and leaf, single plants and single leaves">
</p>
<p align="center"><sub>Real data, 29 June 2023 · pipeline on the <code>AMEED</code> branch</sub></p>

---

## 🧭 Start here

| I want to... | Go to | By |
|---|---|---|
| Run the **whole pipeline with an app** (dates aligned, traits, leaf IDs) | [`Deniston_code` › maize_pipeline_for_sharing](../../tree/Deniston_code/maize_pipeline_for_sharing) | Deniston |
| Separate **plants and shoots** using geometry only | [`fadly` › Src/geometry_segmentation](../../tree/fadly/Src/geometry_segmentation) | Fadly |
| Classify **stem vs leaf** and split single leaves | [`AMEED` › 01_RF_Pipeline](../../tree/AMEED/01_RF_Pipeline) | Ameed |
| Draw **skeletons** and follow **growth** over dates | [`Abirami` › Src](../../tree/Abirami/Src) | Abirami |
| Read the project goals | [`main` › literature review](Docs/literature%20review) | team |

---

## 🔬 The pipeline and who has code for it

```mermaid
flowchart LR
    A["📡 Raw scan"] --> B["🟫 Soil removal"]
    B --> C["🌿 Stem or leaf"]
    C --> D["🌽 Single plants"]
    D --> E["🍃 Single leaves"]
    E --> F["📏 Traits"]
    F --> G["📈 Growth over dates"]
    classDef s fill:#eef3f8,stroke:#336699,color:#173f70
    class A,B,C,D,E,F,G s
```

| Step | Deniston | Fadly | Ameed | Abirami |
|---|:---:|:---:|:---:|:---:|
| 🟫 Soil removal | ✅ | | ✅ | |
| 🌿 Stem or leaf | ✅ rules | | ✅ Random Forest | ✅ rules |
| 🌽 Single plants | uses Fadly's | ✅ | ✅ | |
| 🍃 Single leaves | ✅ DBSCAN | shoots | ✅ tip tracing | ✅ DBSCAN |
| 📏 Traits | ✅ | | length | ✅ |
| 📈 Across dates | ✅ | | early test | ✅ |

---

## 📊 Results

> Scores below come from **different tests on different data**. Do not rank the methods against each other with them.

### 🌿 Ameed · stem or leaf, single leaves

| Test | Result |
|---|---:|
| Stem IoU on a scan date the model never saw | **0.70** |
| Mean IoU (stem and leaf), same test | **0.82** |
| Leaf overlap with 43 hand-cut leaves (tip tracing) | **85 %** |

<p align="center">
  <img src="../../blob/AMEED/01_RF_Pipeline/results/figures/Entire_row_all_scans_side.png?raw=true" width="90%" alt="The whole maize row on five scan dates, stem in brown and leaf in green">
</p>

### 🌽 Fadly · plants and shoots from geometry

| Labelled 21 June scan | Mean IoU |
|---|---:|
| Whole plants | **94.2 %** |
| Shoots | **59.6 %** |

The settings were chosen on this same labelled scan, so expect lower numbers on new data. No trained model is used.

### 🧩 Deniston · full pipeline and cross-date matching

Every plant keeps one name on all dates, and leaves keep a leaf ID. Stage 9 is geometry only.

<p align="center">
  <img src="../../blob/Deniston_code/maize_pipeline_for_sharing/docs/alignment_report/figures/fig10_same_plant_over_time.png?raw=true" width="85%" alt="One plant on four scan dates, seen from above and from the side">
</p>

📄 [Pipeline flow and settings](../../blob/Deniston_code/maize_pipeline_for_sharing/docs/pipeline_flow_and_settings.pdf)

### 📈 Abirami · skeletons and growth of 14 plants

<p align="center">
  <img src="../../blob/Abirami/results/images/growth_analysis/growth_dashboard.png?raw=true" width="75%" alt="Stem length, total leaf length, leaf count and leaf angle over 40 days">
</p>

<details>
<summary><b>More figures</b></summary>

**Following one leaf over five dates**

<img src="../../blob/Abirami/results/images/leaf_output/02_leaf_growth_series.png?raw=true" width="100%" alt="One leaf on five scan dates">

**Stem bases of all dates along the row**

<img src="../../blob/Abirami/results/images/changes_output/row_map_stem_bases.png?raw=true" width="100%" alt="Map of stem base positions">

**Sample ground truth, one label per organ** (from the `Deniston_code` branch)

<img src="../../blob/Deniston_code/maize_pipeline_for_sharing/assets/gt_sample.png?raw=true" width="60%" alt="One plant with a colour for each leaf">

</details>

---

## 🗂 Data

| Scan | P1 | P2 | P3 | P4 | P5 |
|---|---|---|---|---|---|
| Date (2023) | 1 June | 21 June | 29 June | 5 July | 11 July |

* Source: **MuST-C** field scans, PhenoRob, University of Bonn (see [references](#-references)).
* The raw `.las` / `.laz` scans are **not** in this repository. Put your copy in the folder each pipeline expects.
* File names start with the date as `YYMMDD`, for example `230621pc_kinematic_calibration.las`.

---

## ▶️ Quick start

```bash
git clone https://github.com/AmeedNazhurudeen/Moro-research-Project.git
cd Moro-research-Project
git switch <branch>      # Deniston_code · fadly · AMEED · Abirami
```

<details>
<summary><b>Deniston</b> · app or terminal (Python 3.12)</summary>

```bash
cd maize_pipeline_for_sharing
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python plant_structure_to_leaf.py # app   (terminal: python run_pipeline.py)
```
Scans go in `plant_structure_to_leaf_datasets/`. Full guide: [HOW_TO_RUN.md](../../blob/Deniston_code/maize_pipeline_for_sharing/HOW_TO_RUN.md)
</details>

<details>
<summary><b>Fadly</b> · plants and shoots (Python 3.12, soil already removed)</summary>

```bash
pip install -r Src/geometry_segmentation/requirements.txt
python Src/geometry_segmentation/compare_hierarchical_shoots.py \
  --input plants_only.ply --output out \
  --plant component_vote_22mm --shoot consensus_0.60 --voxel-mm 8
```
[Full guide](../../blob/fadly/Src/geometry_segmentation/README.md)
</details>

<details>
<summary><b>Ameed</b> · stem/leaf, plants, leaves</summary>

```bash
cd 01_RF_Pipeline
python pipeline/step1_downsample.py
python pipeline/step2_remove_ground.py
python pipeline/step3_train_predict.py
python pipeline/step4_plant_instances.py
python pipeline/step5_leaf_instances.py
```
Needs the scans and hand labels in `data/`, which are not in this branch. [Pipeline notes](../../blob/AMEED/01_RF_Pipeline/README.md). Latest version: [Ameed_plant_phenotyping](https://github.com/AmeedNazhurudeen/Ameed_plant_phenotyping)
</details>

<details>
<summary><b>Abirami</b> · skeleton, traits, growth</summary>

```bash
pip install -r requirement.txt
python Src/final_final_changes.py --input path/to/plant.las --output_dir results/skeleton_output
python Src/changes.py
python Src/leaf_growth.py --plant_id 1
```
The last two expect per-plant files and local folders. Check the paths at the top of each script first.
</details>

---

## 🤝 Working together

* **One branch per person.** Do not push to someone else's branch, and never force-push.
* **No point clouds or virtual environments** in Git (`*.las`, `*.laz`, `venv/`).
* **State the test with every number:** which scan, which labels, and whether settings were chosen on them.
* **To share code with everyone:** open a pull request into `main`.

### 🎯 Open tasks

- [ ] One shared set of hand labels (plants, stems, leaves)
- [ ] Compare DBSCAN and tip tracing on the **same** leaves
- [ ] Test on a scan date that was not used for settings
- [ ] Estimate the length of hidden leaves (template matching, early test)
- [ ] Check leaf IDs across dates against hand labels
- [ ] Merge the branches into one pipeline

---

## 👥 Team

| Member | Branch |
|---|---|
| **Abdulla Fadly** | `fadly` |
| **Abirami Selvakumar** | `Abirami` |
| **Ameed Nazhurudeen Sheik Ali** | `AMEED` |
| **Deniston Antony** | `Deniston_code` |
| **Varun Teja** | no branch yet |

**Supervisors:** Annika Tobies · Meltem Cantürk · Prof. Lasse Klingbeil

---

## 📚 References

* Y. L. Chong *et al.*, "The Multi-Sensor and Multi-Temporal Dataset of Multiple Crops for In-Field Phenotyping and Monitoring", *Scientific Data* 13:17, 2026. [doi:10.1038/s41597-025-06462-y](https://doi.org/10.1038/s41597-025-06462-y)
* F. Esser *et al.*, "Field Robot for High-Throughput and High-Resolution 3D Plant Phenotyping", *IEEE Robotics & Automation Magazine* 30(4), 2023. [doi:10.1109/MRA.2023.3321402](https://doi.org/10.1109/MRA.2023.3321402)

<sub>This page was drafted with AI assistance from each branch's code and notes. Please correct anything about your own part.</sub>

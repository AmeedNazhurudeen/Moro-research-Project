# 🌱 P20 Plant Segmentation

**Project:** Automated Plant-Scale Phenotyping from Robot-Acquired 3D Field Point Clouds  
**Team:** Plant Segmentation Sub-Team  
**Semester Goal:** Segment individual maize plants from ground-removed LiDAR point clouds

---

## 📁 Folder Structure

```
P20_PlantSegmentation/
├── data/                          ← PUT YOUR .PLY FILE HERE
│   └── test_1_pc_downsampled_outlier_removal.ply
├── notebooks/
│   └── P20_Explore.ipynb          ← Start here for exploration
├── scripts/
│   ├── 01_load_visualize.py       ← Sanity check before anything
│   ├── 02_euclidean_clustering.py ← DBSCAN plant segmentation
│   └── 03_seed_based_segmentation.py ← Seed + region growing
├── output/
│   ├── euclidean/                 ← Results from Script 02
│   └── seed_based/                ← Results from Script 03
├── requirements.txt
├── SETUP.ps1                      ← Run once to set up everything
└── README.md
```

---

## 🚀 Quick Start

### Step 1 — Run Setup (ONE TIME ONLY)
```powershell
# Open PowerShell, navigate to project folder, then:
.\SETUP.ps1
```

### Step 2 — Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3 — Place your data file
Copy `test_1_pc_downsampled_outlier_removal.ply` into the `data/` folder.

### Step 4 — Explore the data
```powershell
jupyter lab
# Open: notebooks/P20_Explore.ipynb
# Select kernel: "P20 Plant Segmentation (3.11)"
```

### Step 5 — Run scripts in order
```powershell
python scripts/01_load_visualize.py
python scripts/02_euclidean_clustering.py
python scripts/03_seed_based_segmentation.py
```

---

## 🔧 Tuning Parameters

### Script 02 — DBSCAN (Euclidean Clustering)
| Parameter | Default | Description |
|-----------|---------|-------------|
| `EPS` | `0.10` m | Search radius. Increase if plants split into pieces. |
| `MIN_POINTS` | `30` | Min points to form a cluster. |
| `MIN_CLUSTER_SIZE` | `100` | Discard clusters smaller than this. |
| `VOXEL_SIZE` | `None` | Optional downsampling for speed. Try `0.02`. |

### Script 03 — Seed-Based Region Growing
| Parameter | Default | Description |
|-----------|---------|-------------|
| `SEED_VOXEL_SIZE` | `0.30` m | Grid size for seed detection. Smaller = more seeds. |
| `GROW_XY_RADIUS` | `0.25` m | Max horizontal distance from seed to join cluster. |
| `GROW_Z_TOLERANCE` | `1.50` m | Max height span within one plant. |
| `MIN_CLUSTER_SIZE` | `50` | Discard tiny clusters. |
| `DENSITY_PERCENTILE` | `60` | Only use high-density cells as seeds. |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---------|----------|
| `File not found` | Check that your .ply is in `data/` |
| Plants are merged together | Decrease `EPS` (Script 02) or `GROW_XY_RADIUS` (Script 03) |
| Plants split into many pieces | Increase `EPS` (Script 02) or `GROW_XY_RADIUS` (Script 03) |
| Too many tiny clusters | Increase `MIN_CLUSTER_SIZE` |
| Script crashes on memory | Set `VOXEL_SIZE = 0.02` to downsample first |
| Open3D window doesn't open | Ensure you are running from the activated `.venv` |

---

## 📦 Dependencies

```
open3d, laspy, lazrs, numpy, pandas, matplotlib,
scipy, scikit-learn, jupyterlab, ipykernel, tqdm, seaborn
```

Install all with:
```powershell
pip install -r requirements.txt
```

---

## 👥 Team

- Ground Removal Team → provides the pre-processed `.ply` file  
- **Plant Segmentation Team** → this repository (Scripts 02 & 03)

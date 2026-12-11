# Geometry-based plant and shoot segmentation

This workflow groups whole plants by their bases, then splits each plant into shoots. It uses 3D scan coordinates, local shape, and routes through nearby points. It was tested on the June 21 and July 5 scans.

## Run on a plants-only point cloud

Use Python 3.12 and run these commands from the repository root. Supply a PLY with `x`, `y`, and `z` vertex coordinates in metres, with the crop row aligned along the Y axis. Remove soil before running the script. Use a new output directory for each run.

```text
python -m pip install -r Src/geometry_segmentation/requirements.txt
python Src/geometry_segmentation/compare_hierarchical_shoots.py --input "path/to/plants_only.ply" --output "path/to/output" --plant component_vote_22mm --shoot consensus_0.60 --voxel-mm 8
```

The July 5 run used a plants-only input reduced on a 4 mm grid before the script ran its internal 8 mm sampling step.

## Outputs

- `plants.ply` contains a `plant_id` for each input point. An ID of `0` means unassigned.
- `shoots.ply` adds `shoot_instance`, a unique ID across the scan, and `shoot_id`, a role within each plant. Role `0` is the main shoot, positive values identify tillers, and `-1` means unassigned.
- `selection.json` records the input and settings for the run.

## Code and benchmark

- `compare_hierarchical_shoots.py` runs plant grouping and combines seven geometry checks for shoot separation.
- `compare_geometry_only.py` supplies local PCA, base detection, stalk tracks, and shortest paths.
- `compare_contact_ownership.py` supplies the direction-aware connection costs.
- `cloud_io.py` reads and writes PLY files. `benchmark_labeled_scan.py` supplies scoring helpers for the original labelled June 21 experiment.

On the revised June 21 reference, this setting reached 94.2% mean plant IoU and 59.6% mean shoot IoU. The July 5 run produced predictions for visual review. The June benchmark scripts refer to local scan files and manual labels. For a new scan, use the explicit `--input` command above.

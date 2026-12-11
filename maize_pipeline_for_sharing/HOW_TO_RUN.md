# How to run

Needs Python 3.12 with Tkinter (python.org installer includes it; on Homebrew: `brew install python-tk@3.12`).

## 1. Set up (once)

```bash
cd maize_pipeline_for_sharing
python3.12 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

scikit-learn is pinned to 1.7.2 because the stem/leaf model
(`plant_instance_fadly/model/et_model.joblib`) was saved with that version.

## 2. Add the scans

The point clouds are not included. Put the `.las` / `.laz` scans in
`plant_structure_to_leaf_datasets/`; the app finds them there on start
(file names such as `230621pc_kinematic_calibration.las`, the first 6 digits
are the date YYMMDD). You can also add scans from another folder in the Setup tab.

## 3. Start the app

```bash
python plant_structure_to_leaf.py
```

Without the app: `python run_pipeline.py`. Results go to `outputs/`.

The ground-truth check needs the hand-labelled plant clouds, which are not
included; the pipeline runs without them.

"""Phase 1: run step4 for scans lacking plant instances (P4, P5); verify plant counts."""
import sys, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rfpipe as R
import step4_plant_instances as S4

bundle = None
for st, f in R.STAGES.items():
    out = R.RESULTS / "instances" / Path(f).stem
    if st == "P1": continue
    if not (out / "plant_summary.csv").exists():
        bundle = bundle or R.load_model()
        S4.process(f, bundle)
    n = len(list(csv.DictReader(open(out / "plant_summary.csv"))))
    print(st, f, "plants", n)

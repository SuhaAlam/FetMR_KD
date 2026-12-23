"""
kd_lowlabel.py — low-label (semi-supervised) experiment.
Only a fraction of the training scans keeps its silver labels (GA-stratified; always includes the 10 scans the
MedSAM teacher head was trained on). With a teacher config, the teachers also supervise ALL remaining training
scans (their labels are never used). Same number of training steps as the full-label run for C0 and C5.
Run:  python kd_lowlabel.py --config C0 --labelled 0.10
      python kd_lowlabel.py --config C5 --labelled 0.10
      python kd_lowlabel.py --config C5 --labelled 0.25 --student SwinUNETR3D --seed 42
Results: results_kd/<student>_<config>_L10_seed42/  (+ labelled_subset.csv listing which scans were labelled)
"""
import sys
from kd_common import run_kd

if __name__ == "__main__":
    a = sys.argv
    config = a[a.index("--config") + 1] if "--config" in a else "C5"
    frac = float(a[a.index("--labelled") + 1]) if "--labelled" in a else 0.10
    student = a[a.index("--student") + 1] if "--student" in a else "SwinUNETR3D"
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 42
    run_kd(config, student, seed, quick="--quick" in a, labelled=frac)

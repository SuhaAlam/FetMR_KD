"""
kd_c0_baseline_seed.py — C0: the student without teachers (reference), same code and settings as C1-C5.
Run:  python kd_c0_baseline_seed.py --seed 42
      python kd_c0_baseline_seed.py --seed 43
      python kd_c0_baseline_seed.py --seed 44 --student SwinUNETR3D
Results: results_kd/<student>_C0_seed<seed>/
"""
import sys
import kd_common as kc
from seg_common import run_experiment

if __name__ == "__main__":
    a = sys.argv
    student = a[a.index("--student") + 1] if "--student" in a else "SwinUNETR3D"
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 43
    cfg = kc.baseline_cfg(student); cfg["seed"] = seed
    if "--quick" in a:
        cfg.update(epochs=2, val_every=1, max_train=4, max_val=2, max_test=2)
    run_experiment(f"{student}_C0_seed{seed}", lambda: kc.build_student(student), **cfg)

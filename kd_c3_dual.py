"""
kd_c3_dual.py — C3: MedSAM + VoxTell -> student, equal weights
Run:  python kd_c3_dual.py                          (main student SwinUNETR3D, seed 42)
      python kd_c3_dual.py --student VNet3D         (other student)
      python kd_c3_dual.py --seed 43                (other seed)
      python kd_c3_dual.py --quick                  (2-epoch pipeline check, results in /tmp/kd_quick)
Results: results_kd/<student>_C3_seed<seed>/  (same files as the baselines)
"""
from kd_common import main

if __name__ == "__main__":
    main("C3")

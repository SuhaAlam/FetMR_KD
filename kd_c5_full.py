"""
kd_c5_full.py — C5: C4 + anatomical feature alignment with GA-conditioned text anchors (ablation)
Run:  python kd_c5_full.py                          (main student SwinUNETR3D, seed 42)
      python kd_c5_full.py --student VNet3D         (other student)
      python kd_c5_full.py --seed 43                (other seed)
      python kd_c5_full.py --quick                  (2-epoch pipeline check, results in /tmp/kd_quick)
Results: results_kd/<student>_C5_seed<seed>/  (same files as the baselines)
"""
from kd_common import main

if __name__ == "__main__":
    main("C5")

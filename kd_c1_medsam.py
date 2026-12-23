"""
kd_c1_medsam.py — C1: MedSAM teacher -> student (2D visual expert, every axial slice)
Run:  python kd_c1_medsam.py                          (main student SwinUNETR3D, seed 42)
      python kd_c1_medsam.py --student VNet3D         (other student)
      python kd_c1_medsam.py --seed 43                (other seed)
      python kd_c1_medsam.py --quick                  (2-epoch pipeline check, results in /tmp/kd_quick)
Results: results_kd/<student>_C1_seed<seed>/  (same files as the baselines)
"""
from kd_common import main

if __name__ == "__main__":
    main("C1")

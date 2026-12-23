"""
kd_c4_adaptive.py — C4 (proposed): MedSAM + VoxTell -> student, reliability-adaptive fusion (per-structure reliability x voxel confidence)
Run:  python kd_c4_adaptive.py                          (main student SwinUNETR3D, seed 42)
      python kd_c4_adaptive.py --student VNet3D         (other student)
      python kd_c4_adaptive.py --seed 43                (other seed)
      python kd_c4_adaptive.py --quick                  (2-epoch pipeline check, results in /tmp/kd_quick)
Results: results_kd/<student>_C4_seed<seed>/  (same files as the baselines)
"""
from kd_common import main

if __name__ == "__main__":
    main("C4")

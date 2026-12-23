"""
kd_c2_voxtell.py — C2: VoxTell teacher -> student (3D language expert, text-prompted maps)
Run:  python kd_c2_voxtell.py                          (main student SwinUNETR3D, seed 42)
      python kd_c2_voxtell.py --student VNet3D         (other student)
      python kd_c2_voxtell.py --seed 43                (other seed)
      python kd_c2_voxtell.py --quick                  (2-epoch pipeline check, results in /tmp/kd_quick)
Results: results_kd/<student>_C2_seed<seed>/  (same files as the baselines)
"""
from kd_common import main

if __name__ == "__main__":
    main("C2")

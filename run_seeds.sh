#!/bin/bash
# Seed robustness: C0 and C4 with seeds 43 and 44 (seed 42 comes from run_ablation.sh).
set -u
cd "$(dirname "$0")"
for seed in 43 44; do
  python kd_c0_baseline_seed.py --student SwinUNETR3D --seed $seed || echo "[failed] C0 seed $seed"
  python kd_c4_adaptive.py --student SwinUNETR3D --seed $seed || echo "[failed] C4 seed $seed"
done
python kd_compare.py

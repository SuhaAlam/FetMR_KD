#!/bin/bash
# Ablation C0-C5 on the SwinUNETR3D student (seed 42), followed by the comparison tables and figures.
# Usage: bash run_ablation.sh 2>&1 | tee ablation.log
set -u
cd "$(dirname "$0")"
python kd_c0_baseline_seed.py --seed 42 || echo "[failed] C0"
for f in kd_c1_medsam.py kd_c2_voxtell.py kd_c3_dual.py kd_c4_adaptive.py kd_c5_full.py; do
  echo "===== $f  $(date)"
  python $f --student SwinUNETR3D --seed 42 || echo "[failed] $f"
done
python kd_compare.py

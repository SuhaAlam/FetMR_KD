#!/bin/bash
# Low-label experiment: 10 % labelled training scans, C0 (labelled scans only) vs C4 (teachers on the rest).
set -u
cd "$(dirname "$0")"
for c in C0 C4; do
  echo "===== $c  labelled 0.10  $(date)"
  python kd_lowlabel.py --config $c --labelled 0.10 --student SwinUNETR3D --seed 42 || echo "[failed] $c"
done
python kd_compare.py

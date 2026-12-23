#!/bin/bash
# Teacher preparation (run once).
#   1. MedSAM few-shot head (K = 10 training scans, seed 0)          -> base environment
#   2. VoxTell zero-shot maps + validation Dice of both teachers   -> voxtell environment
#   3. MedSAM maps, teacher reliability table, BiomedCLIP anchors  -> base environment
# Usage: bash run_teachers.sh 2>&1 | tee teachers.log
set -eu
cd "$(dirname "$0")"
python fs_run.py --model MedSAM --shots 10 --seeds 0
conda run --no-capture-output -n voxtell python zs_voxtell.py
conda run --no-capture-output -n voxtell python make_teachers.py --voxtell
python make_teachers.py

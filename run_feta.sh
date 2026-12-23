#!/bin/bash
# External validation on FeTA 2.4 (set FETA_DIR and FETAL_ATLAS first, see README).
set -eu
cd "$(dirname "$0")"
python feta_eval.py --prepare                                   # rigid alignment to the GA-matched CRL atlas
conda run --no-capture-output -n voxtell python feta_voxtell.py # VoxTell maps and finding prompts
python feta_eval.py                                             # stage 1: frozen models
python feta_eval2.py                                            # stage 2: harmonisation, fusion, calibration
python feta_finetune.py                                         # few-shot fine-tuning (5 cases, 3 draws)

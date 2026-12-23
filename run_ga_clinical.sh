#!/bin/bash
# Gestational age heads (H1-H7) on the frozen C4 student, then the clinical reports for the CRL-2025 test set.
set -eu
cd "$(dirname "$0")"
python ga_regression.py
python clinical_report.py

#!/usr/bin/env bash
# Zero-API-cost reproduction of ALL paper tables, statistical tests, and all 10 figures
# directly from the released raw prediction records in `results/raw/`.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT_DIR}/src"

echo "=== 1. Summary Tables (Tables 2, 3, 4, 6, 7, 9, 12) ==="
python3 report.py testfull
python3 report.py test
python3 report.py test_hybrid
python3 report.py xback
python3 report.py dev

echo "=== 2. Exact McNemar Significance Tests & Bootstrap 95% CIs ==="
python3 significance.py testfull teamem_v4
python3 significance.py test teamem_v4
python3 significance.py test_hybrid teamem_v4
python3 significance.py xback teamem_v4

echo "=== 3. LongMemEval-S Tables & McNemar (Table 8) ==="
python3 report_lme.py lme_v4
python3 report_lme.py lme_v4_hybrid

echo "=== 4. Regenerating All 10 Publication Figures (PNG + Vector PDF) ==="
python3 figures.py

if [ -f "${ROOT_DIR}/data/locomo10.json" ]; then
  echo "=== 5. Hop/Distance Stratification & Worked Case Studies (Tables 5, 10) ==="
  python3 deep_eval.py testfull
  python3 cases.py testfull
else
  echo "=== 5. Skipped deep_eval.py / cases.py (run 'bash scripts/download_data.sh' first) ==="
fi

echo "All zero-cost paper analyses and figures reproduced successfully."

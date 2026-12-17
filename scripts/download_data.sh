#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"
mkdir -p "${DATA_DIR}"

echo "[1/2] Downloading LoCoMo (locomo10.json)..."
curl -fL -o "${DATA_DIR}/locomo10.json" \
  "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"

echo "[2/2] Downloading LongMemEval-S cleaned (~265 MB)..."
curl -fL -o "${DATA_DIR}/longmemeval_s_cleaned.json" \
  "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"

echo "Generating deterministic dev/test split (seed=42)..."
python3 "${ROOT_DIR}/src/data.py"

echo "Done. Datasets ready in ${DATA_DIR}/"

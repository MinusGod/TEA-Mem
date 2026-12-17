#!/usr/bin/env bash
# Full end-to-end experiment reproduction (requires configured `.env` and downloaded datasets).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [ ! -f "${ROOT_DIR}/.env" ]; then
  echo "Error: ${ROOT_DIR}/.env not found. Copy .env.example to .env and configure your API endpoints first."
  exit 1
fi
if [ ! -f "${ROOT_DIR}/data/locomo10.json" ]; then
  echo "Error: data/locomo10.json not found. Run 'bash scripts/download_data.sh' first."
  exit 1
fi

cd "${ROOT_DIR}/src"

# 1. Dev-set validation (Table 12)
python3 data.py
python3 run.py --split dev --tag dev --methods full,rag,memorybank,memgpt,mem0,amem,teamem_v1,teamem
python3 run.py --split dev --tag dev_v4b --methods sessionrag,teamem_v4
python3 run.py --split dev --tag dev_v4b_hybrid --retriever hybrid --methods teamem_v4

# 2. Full LoCoMo Test Set — 1,682 QAs (Tables 2, 3, 5, 7)
python3 run.py --split test --tag testfull --all-qa \
  --methods full,rag,sessionrag,memorybank,memgpt,mem0,amem,teamem_v4,teamem_v4_nofacts,teamem_v4_noexpand

# 3. Balanced 622-QA Component Ablations (Table 4)
python3 run.py --split test --tag test \
  --methods full,rag,sessionrag,memorybank,memgpt,mem0,amem,teamem_v4,teamem_v4_nodualanchor,teamem_v4_norrf,teamem_v4_nodecomp,teamem_v4_notemporal,teamem_v4_nofacts,teamem_v4_noexpand

# 4. Cross-Retriever Generalization: Hybrid BM25 + all-MiniLM-L6-v2 (Table 6)
python3 run.py --split test --tag test_hybrid --retriever hybrid \
  --methods rag,sessionrag,mem0,amem,teamem_v4

# 5. LongMemEval-S 115k-Token Haystacks (Table 8)
if [ -f "${ROOT_DIR}/data/longmemeval_s_cleaned.json" ]; then
  python3 run_lme.py --tag lme_v4 --methods full,rag,sessionrag,teamem_v4_q_norelpack,teamem_v4_q
  python3 run_lme.py --tag lme_v4_hybrid --retriever hybrid --methods rag,sessionrag,teamem_v4_q
fi

# 6. Complete 8-Method Cross-Backbone Robustness: DeepSeek-V4.1-Flash (Table 9)
python3 run.py --split test --tag xback --backbone deepseek --judge qwen \
  --methods full,rag,sessionrag,memorybank,memgpt,mem0,amem,teamem_v4

# 7. Diagnostics: Intermediate Recall & Failure Taxonomy (Tables 5, 11)
python3 recall_eval.py testfull bm25
python3 taxonomy.py testfull teamem_v4 bm25 150

# 8. Regenerate all tables, significance tests, and figures
bash "${ROOT_DIR}/scripts/reproduce_analysis.sh"

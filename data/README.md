# Benchmark Datasets

Third-party benchmark datasets are not redistributed in this MIT-licensed repository. Run `bash scripts/download_data.sh` from the repository root to download them automatically into `data/`.

## 1. LoCoMo (Primary Benchmark)
- **Source**: [snap-research/locomo](https://github.com/snap-research/locomo) (Maharana et al., ACL 2024)
- **Target path**: `data/locomo10.json`
- **Split protocol**:
  - `dev`: `conv-26`, `conv-30` (38 sessions, 788 turns; 144 stratified QAs, seed `42`)
  - `testfull`: `conv-41..50` (8 conversations, 234 sessions, 5,094 turns; all 1,682 QAs)
  - `test`: category-balanced 622-QA stratified subset over `conv-41..50` (seed `42`)
  - Generate `data/split.json` via `python3 src/data.py`.

## 2. LongMemEval-S (Second Benchmark, Cleaned)
- **Source**: [xiaowu0162/longmemeval-cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) (Wu et al., ICLR 2025)
- **Target path**: `data/longmemeval_s_cleaned.json` (~265 MB)
- **Stratified subset IDs**: `data/lme_subset_ids.json` (included; 60 questions, 10 per ability, seed `42`).

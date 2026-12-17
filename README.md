# TEA-Mem: Temporal-Evidence Anchored Memory for Long-Horizon Conversational Agents

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="paper/TEA-Mem.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper PDF"></a>
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg" alt="Python 3.10+">
</p>

<p align="center">
  <b>Yuson Feng, Hanxiao Li</b><br>
  Official implementation, controlled baselines, evaluation suite, and paper reproduction package for <b>TEA-Mem</b>.<br>
  <a href="README_ZH.md">中文说明 (Chinese README)</a> · <a href="paper/TEA-Mem.pdf">Read Paper (PDF)</a>
</p>

---

## Overview

Existing long-term agent memory frameworks largely adopt an *extract-and-replace* paradigm that compresses dialogue into summaries, notes, or deduplicated facts and discards raw turns—imposing an irreversible **write-time compression ceiling**.

**TEA-Mem** (*Temporal-Evidence Anchored Memory*) builds on the principle that **memory extraction should serve as a traceable index, never a substitute for evidence**:

1. **Immutable Evidence Store ($E$) & Append-Only Fact Index ($F$):** Every raw dialogue turn is preserved losslessly; per-session parallel extraction produces atomic facts carrying **weekday-grounded dual temporal anchors** and strictly validated `src` pointers into $E$.
2. **Per-Subquery Max-Normalized Retrieval:** Lightweight query decomposition paired with per-subquery max-normalization and top-1 hop guarantees prevents paraphrase-inflation distortion of naive rank-sum RRF on multi-hop queries.
3. **Dual-Channel Expansion & Two-Tier Relevance-Prioritized Packing:** Fact-linked turns (Channel 1) and relevance-guarded direct raw retrieval (Channel 2) are greedily packed by priority (`Tier 1 > Tier 2 ±1 neighbors`) within a fixed word budget $B$, then re-ordered chronologically with compact dual-anchor headers and explicit `[state]` supersession rules.

<p align="center">
  <img src="paper/figs/fig_arch.png" alt="TEA-Mem Architecture" width="96%">
</p>

---

## Key Results

### 1. Full LoCoMo Test Set (8 Conversations, All 1,682 QAs, Controlled Qwen3.8-Flash + BM25)

| Method | Single | Multi | Temporal | Open | **Overall (1–4)** | Adv. | **F1 (1–4)** | Avg Ctx Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-context *(upper bound)* | 85.4 | 68.2 | 50.4 | 22.9 | 71.4 | 97.1 | 50.3 | 20,662 |
| Naive RAG | 66.3 | 39.7 | 44.2 | 16.9 | 53.9 | 94.4 | 39.6 | 747 |
| Session-RAG *(lossless)* | 83.8 | 48.5 | 50.0 | 25.3 | 66.9 | 94.1 | 47.9 | 2,887 |
| MemoryBank | 58.3 | 47.7 | 36.4 | 24.1 | 49.9 | 94.1 | 33.6 | 1,060 |
| MemGPT | 64.6 | 42.3 | 42.2 | 15.7 | 53.0 | 92.8 | 38.2 | 1,053 |
| Mem0 | 59.4 | 47.7 | 51.6 | 22.9 | 53.4 | 95.7 | 38.3 | 309 |
| A-MEM | 69.3 | 47.7 | 57.8 | 26.5 | 60.4 | 94.9 | 41.6 | 1,003 |
| **TEA-Mem (ours)** | 81.3 | 59.0 | **69.0** | 24.1 | **71.2** | 95.2 | **52.2** | **2,282** |

- **Statistical parity with Full-context at 1/9.1 tokens** ($p = 0.903$, McNemar) and **highest word-level F1 (52.2)**.
- **+10.8 pp over strongest compression baseline A-MEM** ($p < 0.001$) and **+4.2 pp over lossless Session-RAG** ($p < 0.001$) with 21% fewer prompt tokens.
- **+18.6 pp over Full-context on Temporal reasoning** (69.0% vs. 50.4%).

### 2. Cross-Retriever, LongMemEval-S (115k-Token Haystacks), and Cross-Backbone Highlights

- **Cross-Retriever (LoCoMo 622-QA balanced subset):** BM25 **66.5%** → Hybrid (`BM25 + all-MiniLM-L6-v2`) **68.5%** (+6.0 pp over Full-context 62.5%), whereas Session-RAG drops 61.4% → 47.6% under 256-token dense encoder truncation.
- **LongMemEval-S (~109k avg Full-context tokens, $n=60$):** **80.0%** (BM25) / **81.7%** (Hybrid) vs. Full-context **78.3%** at **1/33 tokens** (~3,260 vs. 108,896); relevance-prioritized packing lifts `SS-asst` recall from 40% → **100%** ($p = 0.031$).
- **Cross-Backbone (DeepSeek-V4.1-Flash, all 8 methods):** TEA-Mem retains **#1 among memory systems** (**65.5%** vs. A-MEM 57.4%, $p < 0.001$; statistically indistinguishable from Full-context 67.3%, $p = 0.460$).

---

## Repository Structure

```text
TEA-Mem/
├── LICENSE                       # MIT License
├── CITATION.cff                  # Citation metadata
├── .env.example                  # API endpoint & model configuration template
├── requirements.txt              # Python dependencies
├── data/
│   ├── README.md                 # Official benchmark download instructions
│   └── lme_subset_ids.json       # Stratified 60-QA LongMemEval-S subset IDs (seed=42)
├── scripts/
│   ├── download_data.sh          # Fetch LoCoMo & LongMemEval-S datasets
│   ├── reproduce_analysis.sh     # Zero-API-cost reproduction of all tables, p-values & figures
│   └── reproduce_experiments.sh  # Full end-to-end LLM evaluation pipeline
├── src/
│   ├── llm.py                    # Async OpenAI-compatible LLM client + SHA-256 disk cache
│   ├── bm25.py                   # Pure-Python Okapi BM25 lexical retriever
│   ├── retriever.py              # Unified BM25 / Dense (MiniLM) / Hybrid RRF retriever
│   ├── data.py                   # LoCoMo loader & stratified dev/test splitter
│   ├── lme.py                    # LongMemEval-S adapter (question_date + chrono_idx)
│   ├── methods.py                # TEA-Mem, all 6 ablations, and 7 controlled baselines
│   ├── judge.py                  # Cross-source LLM-as-Judge + token multiset F1
│   ├── run.py / run_lme.py       # Experiment orchestrators for LoCoMo & LongMemEval-S
│   ├── report.py / report_lme.py # Automated Markdown/LaTeX/JSON summary generators
│   ├── significance.py           # Exact two-sided McNemar tests + bootstrap 95% CIs
│   ├── recall_eval.py            # Deterministic Evidence Recall@Context evaluation
│   ├── deep_eval.py              # Hop-count & temporal-distance stratification
│   ├── cases.py                  # Worked case study extractor
│   ├── taxonomy.py               # Two-stage mutually-exclusive failure taxonomy
│   └── figures.py                # Generates all 10 publication figures (PNG + vector PDF)
├── results/
│   ├── summary_*.json            # Aggregated accuracy & token cost summaries
│   ├── significance_*.json       # McNemar p-values & bootstrap 95% CIs
│   ├── recall_*.json             # Intermediate Evidence Recall@Context results
│   ├── deep_eval_testfull.json   # Hop-count & temporal distance breakdown
│   ├── taxonomy_testfull_teamem_v4_bm25.json
│   ├── cases_testfull.json       # Representative worked case studies
│   ├── judge_consistency.json    # Cross-source judge re-grading consistency (97.5%)
│   └── raw/                      # Per-question evaluation logs for all paper tables
└── paper/
    ├── TEA-Mem.pdf               # Paper PDF
    └── figs/                     # All 10 figures (300 DPI PNG + vector PDF)
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/MinusGod/TEA-Mem.git
cd TEA-Mem
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Zero-Cost Verification (Reproduce All Paper Tables, Tests & Figures)

All released per-question records and summaries are included in `results/`. You can verify every table, exact McNemar $p$-value, bootstrap CI, and regenerate all 10 figures with **zero LLM API calls**:

```bash
bash scripts/reproduce_analysis.sh
```

### 3. Running Full Experiments from Scratch

1. **Configure API credentials** (any OpenAI-compatible Chat Completions endpoint works):
   ```bash
   cp .env.example .env
   # Edit `.env` with your LLM_BACKBONE_URL, LLM_JUDGE_URL, model names, and API keys
   ```
2. **Download benchmarks** (LoCoMo & LongMemEval-S):
   ```bash
   bash scripts/download_data.sh
   ```
3. **Run TEA-Mem on LoCoMo** (example on the 622-QA test subset):
   ```bash
   cd src
   python3 run.py --split test --tag my_run --methods tea_mem
   # Or run with Hybrid (BM25 + all-MiniLM-L6-v2) retrieval:
   python3 run.py --split test --tag my_run_hybrid --retriever hybrid --methods tea_mem
   ```
4. **Full paper reproduction** (all 7 baselines, 2×2 & 6-component ablations, Hybrid, LongMemEval-S, Cross-Backbone):
   ```bash
   bash scripts/reproduce_experiments.sh
   ```

> **Note on Method Aliases:** `src/methods.py` registers both clean paper aliases (`tea_mem`, `tea_mem_no_facts`, `tea_mem_no_expand`, `tea_mem_no_decomp`, `tea_mem_no_norm`, `tea_mem_no_dualanchor`, `tea_mem_no_temporal`, `tea_mem_lme`) and canonical experiment log keys (`teamem_v4`, `teamem_v4_q`, etc.) so both fresh runs and raw-log reproduction work seamlessly.

---

## Citation

If you find TEA-Mem helpful in your research, please cite:

```bibtex
@article{feng2026teamem,
  title   = {TEA-Mem: Temporal-Evidence Anchored Memory for Long-Horizon Conversational Agents},
  author  = {Feng, Yuson and Li, Hanxiao},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

---

## License

This project is released under the [MIT License](LICENSE). Third-party benchmark datasets (LoCoMo and LongMemEval) remain subject to their respective original licenses.

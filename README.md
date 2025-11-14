# Financial Sentiment Thesis – Reproducible Pipeline

This repository contains the full analysis stack behind the financial sentiment thesis: baseline models (lexicons and FinBERT), hybrid strategies, robustness evaluations, cost/latency studies, and the artefacts used to build the tables and figures referenced in the manuscript.

The code is designed for **deterministic reproducibility**. Every script loads its inputs from the `results/` directory or regenerates them from raw data under `data/`. Below you will find the environment assumptions, the recommended workflow, and guidance on how to extend or re-run each component.

---

## 1. Environment and Dependencies

| Component | Value / Recommendation |
|-----------|------------------------|
| Operating System | macOS 15.5 (tested) – Linux should work as long as Python ≥ 3.11 is available |
| Python | 3.13.2 (official Anaconda build) |
| Key Libraries | `openai==2.6.0`, `pandas==2.3.1`, `numpy==2.2.6`, `scikit-learn==1.6.1`, `transformers>=4.21.0`, `torch>=1.11.0` |
| Requirements | Install with `python -m pip install -r requirements.txt` |
| GPU | Not required. All experiments were executed on an Apple M2 CPU with 8 GB unified RAM. |

> **OpenAI Access** – Scripts that call ChatGPT (`confidence_based`, cost/latency analysis, token usage) require the environment variable `OPENAI_API_KEY`. Export it before running:  
> `export OPENAI_API_KEY="sk-..."`  
> Calls default to `gpt-4o-mini` with `temperature=0.1` and `max_tokens=150`, matching the thesis.

---

## 2. Repository Layout

```
financial_sentiment_thesis/
├── README.md               # This document
├── requirements.txt        # Python dependencies (lower bounds)
├── data/
│   └── processed/          # Train/test splits of Finance PhraseBank (CSV)
├── results/                # Cached artefacts, generated tables, visualisations
│   ├── baseline_*          # Baseline metrics (FinBERT, Harvard IV-4, Loughran)
│   ├── confidence_*        # Confidence-trigger tables (text & CSV)
│   ├── cost_latency_*      # Cost & latency tables + plots
│   ├── hybrid_*            # Outputs from hybrid strategies
│   ├── robustness_*        # Robustness JSON & text summaries
│   ├── token_usage_*       # Token cost/latency outputs
│   └── visualizations/     # Figures used in the thesis (PNG/PDF)
├── src/
│   ├── models/             # Baseline analyzers + hybrid ensemble
│   ├── evaluation/         # Robustness & imbalance testers
│   ├── utils/              # Persistent cache management, helpers
│   └── ...
├── generate_*.py           # Top-level scripts for each table/figure
└── run_finbert_robustness.py # Standalone FinBERT robustness campaign
```

All scripts write their outputs back to `results/`. The thesis references the files in-place (no additional post-processing required).

---

## 3. Data Preparation

1. **Finance PhraseBank splits**  
   - Train: `data/processed/train_data.csv` (3 876 sentences)  
   - Test: `data/processed/test_data.csv` (969 sentences)  
   These splits were produced once and versioned; no regeneration is required.

2. **FinBERT model weights**  
   Downloaded automatically by `FinBERTAnalyzer` on first use (requires internet).

3. **External datasets**  
   Additional JSON files in `results/` (`external_validation_results.json`, etc.) are already materialised from earlier runs.

---

## 4. Running the Pipeline

1. **Activate your environment**  
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   export OPENAI_API_KEY="sk-..."  # if ChatGPT-dependent steps are required
   ```

2. **Launch the full workflow**  
   ```bash
   python main.py
   ```
   Use `python main.py --help` to inspect optional flags (e.g., `--quick`, `--no-chatgpt`) before running heavy experiments.

3. **Review generated artefacts**  
   - Numerical tables and methodological commentary are documented in `results/RESULTS_OVERVIEW.md`.  
   - Final CSV and Markdown tables for the manuscript reside in `results/tableaux_finaux/`.  
   - Figures appear in `results/visualizations/`.

This sequence reproduces the complete thesis pipeline; no additional manual steps are required beyond supplying valid API credentials when ChatGPT analyses are enabled.

---


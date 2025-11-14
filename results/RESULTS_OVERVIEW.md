# Results Directory Guide

This guide enumerates every curated analytical table stored in `results/tables/`.  It is intended for examiners, replication partners, and future maintainers who require a precise, academically styled description of the evidence cited in the financial sentiment thesis.

---

## Contents

1. [Baseline Evidence Tables](#1-baseline-evidence-tables)
2. [Hybrid Strategy Tables](#2-hybrid-strategy-tables)
3. [Operational Efficiency Tables](#3-operational-efficiency-tables)
4. [Robustness and Statistical Assurance](#4-robustness-and-statistical-assurance)
5. [External Benchmarking Tables](#5-external-benchmarking-tables)
6. [Access, Formats, and Regeneration](#6-access-formats-and-regeneration)
7. [Document Control](#7-document-control)

---

## 1. Baseline Evidence Tables

| Table | Location | Analytical Scope |
|-------|----------|------------------|
| Baseline Comparison | `results/tables/baseline_comparison_table.(txt|csv)` | Consolidates accuracy, precision, recall, weighted F1, latency, and cost per 1 k texts for FinBERT, Harvard IV-4, Loughran-McDonald, and ChatGPT. The table is cited in Chapter 4 as the definitive baseline benchmark. |
| Statistical Comparison | `results/tables/statistical_comparison_table.(txt|csv)` | Presents paired McNemar tests and confidence intervals contrasting each hybrid strategy with the strongest baseline. The table underpins Section 5.1 on statistical significance. |

---

## 2. Hybrid Strategy Tables

| Table | Location | Analytical Scope |
|-------|----------|------------------|
| Hybrid Summary | `results/tables/hybrid_summary_table.(txt|csv)` | Summarises aggregate performance for every hybrid configuration (Accuracy, F1, precision, recall, average confidence). Used to motivate the hybrid selection narrative in Chapter 5. |
| Per-Class Hybrid Metrics | `results/tables/per_class_hybrid_table.(txt|csv)` | Reports per-class (Positive, Neutral, Negative) precision, recall, and F1 for each hybrid strategy. Supports the class-wise discussion in Appendix C. |
| Hybrid Usage & Cost Profile | `results/tables/hybrid_usage_cost_table.(txt|csv)` | Quantifies ChatGPT call frequency, unit cost, and incremental latency per hybrid strategy. This table feeds into the operational feasibility argument in Section 6.2. |

---

## 3. Operational Efficiency Tables

| Table | Location | Analytical Scope |
|-------|----------|------------------|
| Token Usage Summary | `results/tables/token_usage_summary_table.(txt|csv)` | Captures total input tokens, output tokens, aggregate cost, average latency, and token efficiency ratios for each experimental phase. Used in Section 6.1 to justify resource consumption. |
| Scalability Summary | `results/tables/scalability_summary_table.(txt|csv)` | Projects per-text cost and monthly expenditure at a throughput of one million financial texts. Provides the quantitative basis for the scalability scenario analysis in Section 6.3. |

---

## 4. Robustness and Statistical Assurance

| Table | Location | Analytical Scope |
|-------|----------|------------------|
| Robustness Overview | `results/tables/robustness_overview_table.(txt|csv)` | Aggregates synonym-robustness, character-perturbation resilience, class-imbalance stability, and the composite robustness score for all hybrid strategies and FinBERT. Cited in Appendix C.4 as the primary robustness exhibit. |

---

## 5. External Benchmarking Tables

| Table | Location | Analytical Scope |
|-------|----------|------------------|
| Internal vs External Comparison | `results/tables/internal_external_comparison_table.(txt|csv)` | Presents accuracy, macro-F1, and confidence deltas between the internal Finance-PhraseBank evaluation and the FIQA-based external benchmark. Supports Section 5.2 on domain transfer. |

---

## 6. Access, Formats, and Regeneration

- **Formats**: Each table is curated in both Markdown (`.txt`, thesis-ready formatting) and CSV (`.csv`, machine-readable).  The Markdown variants reproduce the exact typography used in the manuscript; the CSV files feed programmatic audits and visualisations.
- **Directory Convention**: All tables referenced above reside exclusively in `results/tables/`. Visualisations and JSON diagnostics are documented separately in the top-level `README.md`.
- **Regeneration Protocol**: After configuring the virtual environment and exporting `OPENAI_API_KEY`, regenerate the complete table suite via:

```bash
python generate_tables_1_and_2.py
python generate_baseline_comparison_table.py
python generate_robustness_table.py
python generate_per_class_table.py
python generate_token_analysis.py
python generate_scalability_table.py
python generate_external_comparison_table.py
python generate_cost_latency_table.py
python generate_hybrid_confusion_matrices.py
python generate_confidence_trigger_analysis.py
```

All scripts overwrite their corresponding outputs to ensure manuscript fidelity.

---

## 7. Document Control

- **Prepared for**: archival submission alongside the financial sentiment thesis (2025).
- **Revision rule**: refresh the tables and this overview whenever metrics, prompts, or robustness experiments are altered.
- **Point of contact**: primary thesis author and reproducibility lead.

---

Prepared for archival submission with the financial sentiment thesis.


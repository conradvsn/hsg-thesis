#!/usr/bin/env python3
"""
Script pour générer un tableau de synthèse de la Robustness Analysis.
"""

import json
from pathlib import Path
import pandas as pd

ROBUSTNESS_FILE = Path("results/complete_8methods_robustness_20251011_034528.json")
SUMMARY_FILE = Path("results/complete_8methods_robustness_summary_20251011_034528.txt")
FINBERT_FILE = Path("results/finbert_robustness_results.json")

def load_robustness_results():
    if not ROBUSTNESS_FILE.exists():
        raise FileNotFoundError(f"{ROBUSTNESS_FILE} n'existe pas")
    with open(ROBUSTNESS_FILE, "r") as f:
        return json.load(f)

def format_name(key):
    mapping = {
        "loughran_mcdonald": "Loughran McDonald",
        "harvard_iv4": "Harvard IV-4",
        "chatgpt": "ChatGPT"
    }
    return mapping.get(key, key.replace("_", " ").title())

def generate_table():
    data = load_robustness_results()
    methods = data["method_results"]

    rows = []
    for key, details in methods.items():
        variation = details["prediction_variation"]
        synonym = details["synonym_robustness"]
        perturb = details["perturbation_robustness"]
        imbalance = details["imbalance_stability"]

        rows.append({
            "Strategy": format_name(key),
            "Overall Score": details["overall_robustness_score"],
            "Prediction Variation": variation["variation_score"],
            "Avg Confidence": variation["avg_confidence"],
            "Synonym Robustness": synonym["robustness_score"],
            "Perturbation Robustness": perturb["overall_perturbation_robustness"],
            "Imbalance Stability": imbalance["average_stability"],
            "Assessment": details["assessment"],
            "Hybrid": "Yes" if details.get("is_hybrid") else "No"
        })

    if FINBERT_FILE.exists():
        with open(FINBERT_FILE, "r") as f:
            finbert_data = json.load(f)
        finbert_results = finbert_data.get("results", {})
        breakdown = finbert_results.get("robustness_breakdown", {})
        base_summary = finbert_data.get("base_summary", {})
        imbalance_summary = finbert_data.get("imbalance_summary", {})

        rows.append({
            "Strategy": "FinBERT",
            "Overall Score": finbert_results.get("overall_robustness_score"),
            "Prediction Variation": base_summary.get("variation_score"),
            "Avg Confidence": base_summary.get("avg_confidence"),
            "Synonym Robustness": breakdown.get("synonym_robustness"),
            "Perturbation Robustness": breakdown.get("perturbation_robustness"),
            "Imbalance Stability": imbalance_summary.get("average_weighted_f1"),
            "Assessment": finbert_results.get("robustness_assessment"),
            "Hybrid": "No"
        })

    df = pd.DataFrame(rows)
    display_df = df.copy()
    for col in ["Overall Score", "Prediction Variation", "Avg Confidence", "Synonym Robustness", "Perturbation Robustness", "Imbalance Stability"]:
        display_df[col] = display_df[col].apply(lambda x: f"{x:.3f}")

    print("=" * 120)
    print("Robustness Analysis Summary")
    print("=" * 120)
    print()
    print(display_df.to_string(index=False))
    print()

    output_txt = Path("results/robustness_analysis_table.txt")
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write("=" * 120 + "\n")
        f.write("Robustness Analysis Summary\n")
        f.write("=" * 120 + "\n\n")
        f.write(display_df.to_string(index=False))
        f.write("\n\n")

    output_csv = Path("results/robustness_analysis_table.csv")
    df.to_csv(output_csv, index=False)

    print(f"✅ Tableau sauvegardé dans: {output_txt}")
    print(f"✅ Tableau CSV sauvegardé dans: {output_csv}")

    if SUMMARY_FILE.exists():
        print(f"ℹ️  Résumé existant: {SUMMARY_FILE}")

if __name__ == "__main__":
    generate_table()


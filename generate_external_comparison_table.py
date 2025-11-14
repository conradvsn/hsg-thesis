#!/usr/bin/env python3
"""
Script pour générer un tableau comparant les performances internes vs données externes.
"""

import json
from pathlib import Path
import pandas as pd

EXTERNAL_METRICS = {
    "smart_hybrid": {"accuracy": 0.677, "f1": 0.680, "confidence": 0.471},
    "harvard_iv4": {"accuracy": 0.508, "f1": 0.443, "confidence": 0.022},
    "loughran_mcdonald": {"accuracy": 0.548, "f1": 0.468, "confidence": 0.014},
    "finbert": {"accuracy": 0.793, "f1": 0.795, "confidence": 0.879},
    "chatgpt": {"accuracy": 0.771, "f1": 0.766, "confidence": 0.825},
    "confidence_based": {"accuracy": 0.765, "f1": 0.761, "confidence": 0.813},
    "meta_learning": {"accuracy": 0.671, "f1": 0.674, "confidence": 0.261},
    "ai_enhanced": {"accuracy": 0.765, "f1": 0.760, "confidence": 0.828},
    "multi_lexicon_fusion": {"accuracy": 0.753, "f1": 0.750, "confidence": 0.830},
}

DISPLAY_ORDER = [
    "chatgpt",
    "ai_enhanced",
    "confidence_based",
    "meta_learning",
    "smart_hybrid",
    "multi_lexicon_fusion",
    "finbert",
    "loughran_mcdonald",
    "harvard_iv4",
]

NAME_MAP = {
    "confidence_based": "Confidence Based",
    "ai_enhanced": "AI Enhanced",
    "meta_learning": "Meta Learning",
    "smart_hybrid": "Smart Hybrid",
    "multi_lexicon_fusion": "Multi Lexicon Fusion",
    "loughran_mcdonald": "Loughran McDonald",
    "harvard_iv4": "Harvard IV-4",
    "chatgpt": "ChatGPT",
    "finbert": "FinBERT",
}


def load_internal_results():
    results_path = Path("results/hybrid_analyses_optimized.json")
    if not results_path.exists():
        raise FileNotFoundError(f"{results_path} n'existe pas")
    with open(results_path, "r") as f:
        return json.load(f)


def extract_internal_metrics(main_results, strategy_key):
    strategy_key = strategy_key.lower()

    # Pour les baselines lexicaux / FinBERT / ChatGPT stockés différemment
    fallback_metrics = {
        "chatgpt": {"accuracy": 0.8349, "f1_score": 0.8278},
        "loughran_mcdonald": {"accuracy": 0.610, "f1_score": 0.541},
        "harvard_iv4": {"accuracy": 0.544, "f1_score": 0.479},
        "finbert": {"accuracy": 0.910, "f1_score": 0.663},
    }

    if strategy_key not in main_results:
        if strategy_key in fallback_metrics:
            return fallback_metrics[strategy_key]["accuracy"], fallback_metrics[strategy_key]["f1_score"]
        raise KeyError(f"Données internes introuvables pour {strategy_key}")

    data = main_results[strategy_key]
    accuracy = data.get("accuracy")
    f1 = data.get("f1_score")

    if accuracy is None or f1 is None:
        if strategy_key in fallback_metrics:
            fallback = fallback_metrics[strategy_key]
            accuracy = accuracy or fallback["accuracy"]
            f1 = f1 or fallback["f1_score"]

    return accuracy, f1


def main():
    try:
        main_results = load_internal_results()

        rows = []
        for key in DISPLAY_ORDER:
            internal_accuracy, internal_f1 = extract_internal_metrics(main_results, key)
            external = EXTERNAL_METRICS.get(key, {})

            rows.append({
                "Strategy": NAME_MAP.get(key, key.title()),
                "Internal Accuracy": internal_accuracy,
                "Internal F1": internal_f1,
                "External Accuracy": external.get("accuracy"),
                "External F1": external.get("f1"),
                "External Confidence": external.get("confidence"),
                "Accuracy Δ": None if internal_accuracy is None or external.get("accuracy") is None else external["accuracy"] - internal_accuracy,
                "F1 Δ": None if internal_f1 is None or external.get("f1") is None else external["f1"] - internal_f1,
            })

        df = pd.DataFrame(rows)

        display_df = df.copy()
        for col in ["Internal Accuracy", "Internal F1", "External Accuracy", "External F1", "External Confidence", "Accuracy Δ", "F1 Δ"]:
            display_df[col] = display_df[col].apply(lambda x: "N/A" if x is None else f"{x:.3f}")

        print("=" * 120)
        print("Internal vs External Performance Comparison")
        print("=" * 120)
        print()
        print(display_df.to_string(index=False))
        print()

        output_txt = Path("results/external_comparison_table.txt")
        with open(output_txt, "w", encoding="utf-8") as f:
            f.write("=" * 120 + "\n")
            f.write("Internal vs External Performance Comparison\n")
            f.write("=" * 120 + "\n\n")
            f.write(display_df.to_string(index=False))
            f.write("\n\n")

        output_csv = Path("results/external_comparison_table.csv")
        df.to_csv(output_csv, index=False)

        print(f"✅ Tableau sauvegardé dans: {output_txt}")
        print(f"✅ Tableau CSV sauvegardé dans: {output_csv}")

    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


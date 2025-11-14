#!/usr/bin/env python3
"""
Recompute FinBERT metrics on the Finance-PhraseBank test set.
"""

import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

from src.models.finbert_analyzer import FinBERTAnalyzer


def load_test_data() -> pd.DataFrame:
    dataset_path = Path("data/processed/test_data.csv")
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} n'existe pas")
    df = pd.read_csv(dataset_path)
    return df[['text', 'sentiment']].copy()


def analyze_texts(analyzer: FinBERTAnalyzer, texts: List[str], batch_size: int = 32):
    predictions = []
    confidences = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_results = analyzer.analyze_batch(batch, batch_size=batch_size)
        for result in batch_results:
            predictions.append(result.get('sentiment', 'neutral'))
            confidences.append(result.get('confidence', 0.0))

    return predictions, confidences


def main():
    print("🤖 Initialisation FinBERT…")
    analyzer = FinBERTAnalyzer()

    print("📚 Chargement des données de test…")
    df = load_test_data()
    texts = df['text'].tolist()
    true_labels = df['sentiment'].tolist()

    print("🔍 Analyse des textes…")
    predictions, confidences = analyze_texts(analyzer, texts)

    print("📈 Calcul des métriques…")
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predictions, average='weighted', zero_division=0
    )

    report = classification_report(
        true_labels, predictions, digits=3, zero_division=0, output_dict=True
    )

    avg_confidence = float(np.mean(confidences))

    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        if isinstance(obj, (np.integer, )):
            return int(obj)
        if isinstance(obj, (np.floating, )):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    results = {
        "sample_size": len(df),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "avg_confidence": avg_confidence,
        "per_class_metrics": report,
        "prediction_distribution": dict(pd.Series(predictions).value_counts()),
    }

    output_path = Path("results/finbert_recomputed_metrics.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(make_serializable(results), f, indent=2, ensure_ascii=False)

    print()
    print("=== FinBERT Metrics (Recomputed) ===")
    print(f"Accuracy  : {accuracy:.3f}")
    print(f"Precision : {precision:.3f}")
    print(f"Recall    : {recall:.3f}")
    print(f"F1-score  : {f1:.3f}")
    print(f"Avg confidence: {avg_confidence:.3f}")
    print("===============================")
    print(f"✅ Résultats sauvegardés dans: {output_path}")


if __name__ == "__main__":
    main()


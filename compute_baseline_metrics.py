#!/usr/bin/env python3
"""
Recalcule les métriques (Accuracy, Precision, Recall, F1) et la latence moyenne
pour les analyseurs FinBERT, Loughran-McDonald et Harvard IV-4.
Les résultats sont sauvegardés dans `results/baseline_metrics_<strategy>.json`.
"""

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

from src.models.finbert_analyzer import FinBERTAnalyzer
from src.models.harvard_analyzer import PysentimentAnalyzer


def load_dataset() -> pd.DataFrame:
    dataset_path = Path("data/processed/test_data.csv")
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} n'existe pas")
    df = pd.read_csv(dataset_path)
    return df[['text', 'sentiment']].copy()


def analyze_with_latency(analyzer, texts: List[str], batch_size: int = 32) -> Tuple[List[str], List[float], float]:
    predictions = []
    confidences = []
    total_time = 0.0

    # Si l'analyseur possède analyze_batch, l'utiliser
    if hasattr(analyzer, "analyze_batch"):
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            start = time.perf_counter()
            batch_results = analyzer.analyze_batch(batch, batch_size=batch_size)
            total_time += time.perf_counter() - start
            for result in batch_results:
                predictions.append(result.get('sentiment', 'neutral'))
                confidences.append(result.get('confidence', 0.0))
    else:
        for text in texts:
            start = time.perf_counter()
            result = analyzer.analyze_sentiment(text)
            total_time += time.perf_counter() - start
            predictions.append(result.get('sentiment', 'neutral'))
            confidences.append(result.get('confidence', 0.0))

    avg_latency_ms = (total_time / len(texts)) * 1000 if texts else 0.0
    return predictions, confidences, avg_latency_ms


def compute_metrics(true_labels: List[str], predictions: List[str]) -> Dict[str, float]:
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predictions, average='weighted', zero_division=0
    )
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }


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


def save_results(strategy_key: str, data: Dict):
    output_path = Path(f"results/baseline_metrics_{strategy_key}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(make_serializable(data), f, indent=2, ensure_ascii=False)
    print(f"✅ Résultats sauvegardés: {output_path}")


def main():
    df = load_dataset()
    texts = df['text'].tolist()
    true_labels = df['sentiment'].tolist()

    analyzers: Dict[str, Callable[[], object]] = {
        "finbert": lambda: FinBERTAnalyzer(),
        "loughran_mcdonald": lambda: PysentimentAnalyzer("lm"),
        "harvard_iv4": lambda: PysentimentAnalyzer("hiv4")
    }

    for key, constructor in analyzers.items():
        print(f"\n=== Analyse {key} ===")
        analyzer = constructor()
        predictions, confidences, avg_latency = analyze_with_latency(analyzer, texts)
        metrics = compute_metrics(true_labels, predictions)

        report = classification_report(true_labels, predictions, digits=3, zero_division=0, output_dict=True)

        results = {
            "sample_size": len(texts),
            "metrics": metrics,
            "avg_confidence": float(np.mean(confidences)),
            "latency_ms": avg_latency,
            "prediction_distribution": dict(pd.Series(predictions).value_counts()),
            "report": report
        }

        save_results(key, results)
        print(f"Accuracy: {metrics['accuracy']:.3f} | F1: {metrics['f1_score']:.3f} | Latency: {avg_latency:.1f} ms")


if __name__ == "__main__":
    main()


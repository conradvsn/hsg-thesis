#!/usr/bin/env python3
"""
Exécute une évaluation de robustesse uniquement pour FinBERT
et enregistre les résultats dans le dossier `results`.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from types import MethodType

from src.models.finbert_analyzer import FinBERTAnalyzer
from src.evaluation.robustness_tester import FinancialRobustnessTester


def load_test_data(sample_size: int = 24) -> pd.DataFrame:
    """
    Charge un échantillon du jeu de test pour l'évaluation de robustesse.
    Utilise la même taille (24) que les évaluations hybrid/baseline précédentes.
    """
    dataset_path = Path("data/processed/test_data.csv")
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} n'existe pas")

    df = pd.read_csv(dataset_path)

    # Conserver les colonnes nécessaires et échantillonner
    df = df[['text', 'sentiment']].copy()
    # Utiliser un seed fixe pour reproductibilité
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    return df


def run_finbert_robustness():
    print("🤖 Initialisation FinBERT pour test de robustesse…")
    analyzer = FinBERTAnalyzer()
    tester = FinancialRobustnessTester(analyzer)

    # Remplacer la méthode de création d'échantillon déséquilibré (finbert pipeline + offline)
    def _create_imbalanced_sample(self, df: pd.DataFrame, minority_ratio: float) -> pd.DataFrame:
        class_counts = df['sentiment'].value_counts()
        majority_class = class_counts.index[0]
        minority_classes = class_counts.index[1:]

        total_sample_size = min(200, len(df))
        minority_size = int(total_sample_size * minority_ratio)
        majority_size = max(total_sample_size - minority_size, 1)

        majority_sample = df[df['sentiment'] == majority_class].sample(
            n=min(majority_size, len(df[df['sentiment'] == majority_class])),
            random_state=42
        )

        minority_sample = pd.DataFrame()
        for minority_class in minority_classes:
            class_df = df[df['sentiment'] == minority_class]
            if len(class_df) > 0:
                sample_size = max(minority_size // max(len(minority_classes), 1), 1)
                class_sample = class_df.sample(
                    n=min(sample_size, len(class_df)),
                    random_state=42
                )
                minority_sample = pd.concat([minority_sample, class_sample])

        return pd.concat([majority_sample, minority_sample]).sample(frac=1, random_state=42)

    def imbalanced_class_robustness(self, texts, sentiments, imbalance_ratios=[0.1, 0.3, 0.5]):
        from sklearn.metrics import classification_report

        df = pd.DataFrame({'text': texts, 'sentiment': sentiments})
        results = {}

        for ratio in imbalance_ratios:
            imbalanced_df = self._create_imbalanced_sample(df, ratio)

            predictions = []
            for text in imbalanced_df['text']:
                pred = self.analyzer.analyze_sentiment(text)
                predictions.append(pred['sentiment'])

            true_labels = imbalanced_df['sentiment'].tolist()
            try:
                report = classification_report(true_labels, predictions, output_dict=True, zero_division=0)
                results[f'ratio_{ratio}'] = {
                    'sample_size': len(imbalanced_df),
                    'class_distribution': dict(pd.Series(true_labels).value_counts()),
                    'predictions_distribution': dict(pd.Series(predictions).value_counts()),
                    'macro_f1': report['macro avg']['f1-score'],
                    'weighted_f1': report['weighted avg']['f1-score'],
                    'per_class_f1': {
                        label: metrics['f1-score']
                        for label, metrics in report.items()
                        if label not in ['accuracy', 'macro avg', 'weighted avg']
                    }
                }
            except Exception as e:
                results[f'ratio_{ratio}'] = {'error': str(e)}

        return results

    tester._create_imbalanced_sample = MethodType(_create_imbalanced_sample, tester)
    tester.imbalanced_class_robustness = MethodType(imbalanced_class_robustness, tester)

    print("📚 Chargement du jeu de test…")
    test_df = load_test_data()
    base_texts = test_df['text'].tolist()
    base_sentiments = test_df['sentiment'].tolist()

    print("🔍 Calcul des prédictions de base FinBERT…")
    base_results = analyzer.analyze_batch(base_texts)
    base_predictions = [res.get('sentiment', 'neutral') for res in base_results]
    base_confidences = [res.get('confidence', 0.0) for res in base_results]
    avg_confidence = float(np.mean(base_confidences)) if base_confidences else 0.0
    variation_score = len(set(base_predictions)) / len(base_predictions) if base_predictions else 0.0

    print("🛡️ Lancement de l'évaluation de robustesse (FinBERT)…")
    results = tester.comprehensive_robustness_evaluation(test_df)

    imbalance_scores = []
    for item in results.get('imbalance_results', {}).values():
        if isinstance(item, dict):
            score = item.get('weighted_f1')
            if score is not None:
                imbalance_scores.append(float(score))
    imbalance_stability = float(np.mean(imbalance_scores)) if imbalance_scores else None

    # Ajouter métadonnées
    output = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation_metadata": {
            "model": "FinBERT",
            "version": "Standalone Robustness Evaluation",
            "test_texts_count": len(test_df)
        },
        "results": results,
        "base_summary": {
            "sample_size": len(base_predictions),
            "avg_confidence": avg_confidence,
            "variation_score": variation_score,
            "prediction_distribution": pd.Series(base_predictions).value_counts().to_dict(),
            "avg_confidence_per_class": pd.Series(base_confidences).groupby(pd.Series(base_predictions)).mean().to_dict()
        },
        "imbalance_summary": {
            "average_weighted_f1": imbalance_stability
        }
    }

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    output_json = output_dir / "finbert_robustness_results.json"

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

    serializable_output = make_serializable(output)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(serializable_output, f, indent=2, ensure_ascii=False)

    print(f"✅ Résultats sauvegardés dans: {output_json}")

    # Afficher un résumé rapide
    overall = results.get("overall_robustness_score", 0.0)
    assessment = results.get("robustness_assessment", "N/A")
    print()
    print("=== Résumé FinBERT Robustness ===")
    print(f"Score global: {overall:.3f}")
    print(f"Évaluation : {assessment}")
    print("===============================")


if __name__ == "__main__":
    run_finbert_robustness()


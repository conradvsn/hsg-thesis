#!/usr/bin/env python3
"""Script pour lancer la validation externe avec 500 échantillons FiQA."""

import sys
import json
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from src.evaluation.external_validator import ExternalValidator

def main():
    """Lance la validation externe avec vrais labels FiQA."""
    
    print("🎯 === VALIDATION EXTERNE SUR VRAIS LABELS FiQA ===")
    print("📊 Échantillon: 100 textes (test rapide)")
    print("🏷️  Labels: Humains (FiQA dataset)")
    print("=" * 60)
    
    # Créer le validateur externe
    validator = ExternalValidator(academic_mode=True)
    
    # Lancer la validation avec 500 échantillons
    results = validator.validate_all_strategies(sample_size=500)
    
    # Extraire et afficher les résultats
    print("\\n🏆 === RÉSULTATS VALIDATION EXTERNE ===")
    
    # 1. Stratégies Hybrides
    if 'hybrid_strategies' in results:
        print("\\n🔗 STRATÉGIES HYBRIDES:")
        for strategy, metrics in results['hybrid_strategies'].items():
            if isinstance(metrics, dict) and 'accuracy' in metrics:
                acc = metrics['accuracy'] * 100
                f1 = metrics.get('f1_score', 0) * 100
                print(f"  • {strategy:<25} Accuracy: {acc:5.1f}%  F1: {f1:5.1f}%")
    
    # 2. Analyseurs Individuels
    if 'individual_analyzers' in results:
        print("\\n🏛️  ANALYSEURS INDIVIDUELS:")
        for analyzer, metrics in results['individual_analyzers'].items():
            if isinstance(metrics, dict) and 'accuracy' in metrics:
                acc = metrics['accuracy'] * 100
                f1 = metrics.get('f1_score', 0) * 100
                print(f"  • {analyzer:<25} Accuracy: {acc:5.1f}%  F1: {f1:5.1f}%")
    
    # 3. Sauvegarder les résultats détaillés
    results_file = Path("results/external_validation_fiqa_500.json")
    results_file.parent.mkdir(exist_ok=True)
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\\n💾 Résultats détaillés sauvés: {results_file}")
    print("=" * 60)

if __name__ == "__main__":
    main()
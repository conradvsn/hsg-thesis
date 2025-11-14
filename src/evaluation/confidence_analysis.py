"""Module d'analyse avancée de l'impact des seuils de confiance sur les performances."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Optional, Tuple
import logging
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter

class ConfidenceThresholdAnalyzer:
    """
    Analyseur avancé de l'impact des seuils de confiance sur les performances.
    
    Justification académique: Les modèles de sentiment produisent des scores de confiance
    qui peuvent être utilisés pour filtrer les prédictions incertaines et améliorer
    les performances globales. Cette analyse est cruciale pour le déploiement industriel.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def comprehensive_confidence_analysis(self, y_true: List[str], 
                                        predictions_with_confidence: List[Dict[str, Any]],
                                        thresholds: np.ndarray = None) -> Dict[str, Any]:
        """
        Analyse complète de l'impact des seuils de confiance.
        
        Args:
            y_true: Vrais labels
            predictions_with_confidence: Prédictions avec confiance [{'sentiment': str, 'confidence': float}]
            thresholds: Seuils à tester
            
        Returns:
            Analyse complète des seuils de confiance
        """
        if thresholds is None:
            thresholds = np.linspace(0.0, 1.0, 21)  # 0.0, 0.05, 0.1, ..., 1.0
        
        self.logger.info(f"Analyse de {len(thresholds)} seuils de confiance")
        
        # 1. Analyse par seuil
        threshold_results = []
        
        for threshold in thresholds:
            # Filtrer par seuil de confiance
            filtered_indices = [
                i for i, pred in enumerate(predictions_with_confidence) 
                if pred.get('confidence', 0) >= threshold
            ]
            
            if len(filtered_indices) == 0:
                continue
            
            # Extraire les données filtrées
            y_true_filtered = [y_true[i] for i in filtered_indices]
            y_pred_filtered = [predictions_with_confidence[i]['sentiment'] for i in filtered_indices]
            confidences_filtered = [predictions_with_confidence[i]['confidence'] for i in filtered_indices]
            
            # Métriques
            try:
                report = classification_report(y_true_filtered, y_pred_filtered, 
                                             output_dict=True, zero_division=0)
                
                threshold_results.append({
                    'threshold': float(threshold),
                    'num_samples': len(filtered_indices),
                    'coverage': len(filtered_indices) / len(y_true),
                    'accuracy': report['accuracy'],
                    'weighted_f1': report['weighted avg']['f1'],
                    'weighted_precision': report['weighted avg']['precision'],
                    'weighted_recall': report['weighted avg']['recall'],
                    'avg_confidence': np.mean(confidences_filtered),
                    'std_confidence': np.std(confidences_filtered),
                    'per_class_metrics': {
                        label: {
                            'precision': metrics['precision'],
                            'recall': metrics['recall'],
                            'f1': metrics['f1-score']
                        }
                        for label, metrics in report.items()
                        if label not in ['accuracy', 'macro avg', 'weighted avg']
                    }
                })
            except Exception as e:
                self.logger.warning(f"Erreur calcul métriques pour seuil {threshold}: {e}")
        
        # 2. Analyse de la distribution des confiances
        all_confidences = [pred.get('confidence', 0) for pred in predictions_with_confidence]
        confidence_distribution = self._analyze_confidence_distribution(all_confidences, y_true, predictions_with_confidence)
        
        # 3. Trouver le seuil optimal
        optimal_threshold = self._find_optimal_threshold(threshold_results)
        
        # 4. Analyse des erreurs par niveau de confiance
        error_analysis = self._analyze_errors_by_confidence(y_true, predictions_with_confidence)
        
        return {
            'threshold_results': threshold_results,
            'confidence_distribution': confidence_distribution,
            'optimal_threshold': optimal_threshold,
            'error_analysis': error_analysis,
            'summary': self._generate_confidence_summary(threshold_results, optimal_threshold)
        }
    
    def _analyze_confidence_distribution(self, confidences: List[float], 
                                       y_true: List[str], 
                                       predictions: List[Dict]) -> Dict[str, Any]:
        """Analyse la distribution des scores de confiance."""
        
        # Distribution globale
        confidence_stats = {
            'mean': np.mean(confidences),
            'std': np.std(confidences),
            'min': np.min(confidences),
            'max': np.max(confidences),
            'q25': np.percentile(confidences, 25),
            'q50': np.percentile(confidences, 50),
            'q75': np.percentile(confidences, 75)
        }
        
        # Distribution par classe
        class_confidence = {}
        for true_label in set(y_true):
            class_indices = [i for i, label in enumerate(y_true) if label == true_label]
            class_confidences = [confidences[i] for i in class_indices]
            
            class_confidence[true_label] = {
                'mean': np.mean(class_confidences),
                'std': np.std(class_confidences),
                'count': len(class_confidences)
            }
        
        # Distribution par exactitude de prédiction
        correct_confidences = []
        incorrect_confidences = []
        
        for i, (true_label, pred) in enumerate(zip(y_true, predictions)):
            if pred['sentiment'] == true_label:
                correct_confidences.append(confidences[i])
            else:
                incorrect_confidences.append(confidences[i])
        
        accuracy_confidence = {
            'correct_predictions': {
                'mean': np.mean(correct_confidences) if correct_confidences else 0,
                'count': len(correct_confidences)
            },
            'incorrect_predictions': {
                'mean': np.mean(incorrect_confidences) if incorrect_confidences else 0,
                'count': len(incorrect_confidences)
            }
        }
        
        return {
            'global_stats': confidence_stats,
            'by_class': class_confidence,
            'by_accuracy': accuracy_confidence
        }
    
    def _find_optimal_threshold(self, threshold_results: List[Dict]) -> Dict[str, Any]:
        """Trouve le seuil optimal selon différents critères."""
        
        if not threshold_results:
            return {'error': 'Aucun résultat de seuil disponible'}
        
        # Critères d'optimisation
        criteria = {}
        
        # 1. Meilleur F1-score
        best_f1 = max(threshold_results, key=lambda x: x['weighted_f1'])
        criteria['best_f1'] = {
            'threshold': best_f1['threshold'],
            'f1_score': best_f1['weighted_f1'],
            'accuracy': best_f1['accuracy'],
            'coverage': best_f1['coverage']
        }
        
        # 2. Meilleure accuracy
        best_acc = max(threshold_results, key=lambda x: x['accuracy'])
        criteria['best_accuracy'] = {
            'threshold': best_acc['threshold'],
            'accuracy': best_acc['accuracy'],
            'f1_score': best_acc['weighted_f1'],
            'coverage': best_acc['coverage']
        }
        
        # 3. Meilleur compromis précision-couverture (F1 * coverage)
        best_compromise = max(threshold_results, key=lambda x: x['weighted_f1'] * x['coverage'])
        criteria['best_compromise'] = {
            'threshold': best_compromise['threshold'],
            'compromise_score': best_compromise['weighted_f1'] * best_compromise['coverage'],
            'f1_score': best_compromise['weighted_f1'],
            'coverage': best_compromise['coverage']
        }
        
        # 4. Seuil avec coverage >= 80% et meilleur F1
        high_coverage_results = [r for r in threshold_results if r['coverage'] >= 0.8]
        if high_coverage_results:
            best_high_coverage = max(high_coverage_results, key=lambda x: x['weighted_f1'])
            criteria['best_high_coverage'] = {
                'threshold': best_high_coverage['threshold'],
                'f1_score': best_high_coverage['weighted_f1'],
                'coverage': best_high_coverage['coverage']
            }
        
        return criteria
    
    def _analyze_errors_by_confidence(self, y_true: List[str], 
                                    predictions: List[Dict]) -> Dict[str, Any]:
        """Analyse les erreurs selon les niveaux de confiance."""
        
        # Bins de confiance
        confidence_bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
        
        error_analysis = {}
        
        for low, high in confidence_bins:
            bin_name = f"{low:.1f}-{high:.1f}"
            
            # Filtrer par bin de confiance
            bin_indices = [
                i for i, pred in enumerate(predictions)
                if low <= pred.get('confidence', 0) < high
            ]
            
            if not bin_indices:
                error_analysis[bin_name] = {'count': 0, 'error_rate': 0.0}
                continue
            
            # Calculer le taux d'erreur
            bin_errors = sum(
                1 for i in bin_indices 
                if y_true[i] != predictions[i]['sentiment']
            )
            
            error_analysis[bin_name] = {
                'count': len(bin_indices),
                'errors': bin_errors,
                'error_rate': bin_errors / len(bin_indices),
                'accuracy': 1 - (bin_errors / len(bin_indices))
            }
        
        return error_analysis
    
    def _generate_confidence_summary(self, threshold_results: List[Dict], 
                                   optimal_thresholds: Dict) -> str:
        """Génère un résumé de l'analyse de confiance."""
        
        if not threshold_results or not optimal_thresholds:
            return "Analyse de confiance incomplète"
        
        summary_lines = [
            "RÉSUMÉ DE L'ANALYSE DE CONFIANCE",
            "=" * 40,
            "",
            f"Seuils testés: {len(threshold_results)}",
            f"Performance sans seuil: F1={threshold_results[0]['weighted_f1']:.3f}, Acc={threshold_results[0]['accuracy']:.3f}",
            ""
        ]
        
        # Seuils optimaux
        if 'best_f1' in optimal_thresholds:
            best_f1 = optimal_thresholds['best_f1']
            summary_lines.extend([
                f"🎯 SEUIL OPTIMAL (F1): {best_f1['threshold']:.2f}",
                f"   F1-Score: {best_f1['f1_score']:.3f}",
                f"   Accuracy: {best_f1['accuracy']:.3f}",
                f"   Coverage: {best_f1['coverage']:.1%}",
                ""
            ])
        
        if 'best_compromise' in optimal_thresholds:
            compromise = optimal_thresholds['best_compromise']
            summary_lines.extend([
                f"⚖️ SEUIL COMPROMIS: {compromise['threshold']:.2f}",
                f"   Score compromis: {compromise['compromise_score']:.3f}",
                f"   Coverage: {compromise['coverage']:.1%}",
                ""
            ])
        
        # Impact du seuillage
        no_threshold = threshold_results[0]
        best_threshold = optimal_thresholds.get('best_f1', {})
        
        if best_threshold:
            f1_improvement = best_threshold['f1_score'] - no_threshold['weighted_f1']
            acc_improvement = best_threshold['accuracy'] - no_threshold['accuracy']
            
            summary_lines.extend([
                "📈 IMPACT DU SEUILLAGE:",
                f"   Amélioration F1: +{f1_improvement:.3f}",
                f"   Amélioration Accuracy: +{acc_improvement:.3f}",
                f"   Réduction échantillons: {1-best_threshold['coverage']:.1%}",
            ])
        
        return "\n".join(summary_lines)

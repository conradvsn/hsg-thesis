"""Module d'évaluation des performances."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class SentimentEvaluator:
    """Évaluateur de performance pour l'analyse de sentiment."""
    
    def __init__(self):
        self.labels = ['positive', 'neutral', 'negative']
    
    def compute_metrics(self, y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
        """Calcule les métriques de performance."""
        
        # Métriques globales
        accuracy = accuracy_score(y_true, y_pred)
        
        # Métriques par classe
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=self.labels, average=None, zero_division=0
        )
        
        # Moyennes
        macro_avg = precision_recall_fscore_support(
            y_true, y_pred, labels=self.labels, average='macro', zero_division=0
        )
        
        weighted_avg = precision_recall_fscore_support(
            y_true, y_pred, labels=self.labels, average='weighted', zero_division=0
        )
        
        results = {
            'accuracy': accuracy,
            'macro_avg': {
                'precision': macro_avg[0],
                'recall': macro_avg[1],
                'f1': macro_avg[2]
            },
            'weighted_avg': {
                'precision': weighted_avg[0],
                'recall': weighted_avg[1],
                'f1': weighted_avg[2]
            },
            'per_class': {}
        }
        
        # Résultats par classe
        for i, label in enumerate(self.labels):
            results['per_class'][label] = {
                'precision': precision[i],
                'recall': recall[i],
                'f1': f1[i],
                'support': support[i]
            }
        
        return results
    
    def analyze_confidence_thresholds(self, predictions: List[Dict], 
                                   y_true: List[str]) -> Dict[str, Any]:
        """Analyse l'impact des seuils de confiance."""
        
        from ..config.settings import config
        
        threshold_results = {}
        
        for threshold in config.CONFIDENCE_THRESHOLDS:
            # Filtrer par seuil de confiance
            filtered_preds = []
            filtered_true = []
            
            for i, pred in enumerate(predictions):
                if pred.get('confidence', 0) >= threshold:
                    filtered_preds.append(pred['sentiment'])
                    filtered_true.append(y_true[i])
            
            if filtered_preds:
                metrics = self.compute_metrics(filtered_true, filtered_preds)
                coverage = len(filtered_preds) / len(predictions)
                
                threshold_results[threshold] = {
                    'metrics': metrics,
                    'coverage': coverage,
                    'predictions_retained': len(filtered_preds)
                }
            else:
                threshold_results[threshold] = {
                    'metrics': None,
                    'coverage': 0.0,
                    'predictions_retained': 0
                }
        
        return threshold_results
    
    def create_confusion_matrix_plot(self, y_true: List[str], y_pred: List[str], 
                                   title: str, save_path: str = None):
        """Crée une matrice de confusion visualisée."""
        
        cm = confusion_matrix(y_true, y_pred, labels=self.labels)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.labels, yticklabels=self.labels)
        plt.title(title)
        plt.xlabel('Prédictions')
        plt.ylabel('Vraies Étiquettes')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

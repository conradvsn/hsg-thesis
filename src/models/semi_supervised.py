"""Module d'apprentissage semi-supervisé pour l'analyse de sentiment financier."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
from collections import Counter

class SemiSupervisedHybridTrainer:
    """
    Entraîneur semi-supervisé pour modèles hybrides.
    
    Justification: Les données financières étiquetées sont rares et coûteuses.
    Cette approche exploite les données non-étiquetées abundantes pour améliorer
    les performances via pseudo-labeling et self-training.
    """
    
    def __init__(self, hybrid_analyzer, confidence_threshold: float = 0.8):
        """
        Initialise l'entraîneur semi-supervisé.
        
        Args:
            hybrid_analyzer: Analyseur hybride de base
            confidence_threshold: Seuil de confiance pour pseudo-labeling
        """
        self.analyzer = hybrid_analyzer
        self.confidence_threshold = confidence_threshold
        self.logger = logging.getLogger(__name__)
        
        # Historique d'apprentissage
        self.training_history = []
        self.pseudo_labeled_data = []
        
    def self_training_iteration(self, labeled_data: pd.DataFrame, 
                              unlabeled_data: pd.DataFrame, 
                              max_pseudo_samples: int = 500) -> Dict[str, Any]:
        """
        Effectue une itération de self-training.
        
        Args:
            labeled_data: Données étiquetées (colonnes: text, sentiment)
            unlabeled_data: Données non-étiquetées (colonne: text)
            max_pseudo_samples: Nombre maximum d'échantillons pseudo-étiquetés
            
        Returns:
            Résultats de l'itération
        """
        self.logger.info(f"Début itération self-training sur {len(unlabeled_data)} échantillons")
        
        # 1. Prédictions sur données non-étiquetées
        predictions = []
        confidences = []
        
        for text in unlabeled_data['text']:
            result = self.analyzer.analyze_sentiment(text)
            predictions.append(result['sentiment'])
            confidences.append(result.get('confidence', 0.5))
        
        unlabeled_data = unlabeled_data.copy()
        unlabeled_data['predicted_sentiment'] = predictions
        unlabeled_data['confidence'] = confidences
        
        # 2. Filtrage par confiance
        high_confidence_mask = unlabeled_data['confidence'] >= self.confidence_threshold
        high_confidence_data = unlabeled_data[high_confidence_mask]
        
        self.logger.info(f"Échantillons haute confiance: {len(high_confidence_data)}")
        
        if len(high_confidence_data) == 0:
            return {
                'pseudo_labeled_count': 0,
                'confidence_distribution': Counter(predictions),
                'avg_confidence': np.mean(confidences),
                'message': 'Aucun échantillon haute confiance trouvé'
            }
        
        # 3. Équilibrage des classes pseudo-étiquetées
        pseudo_samples = self._balanced_pseudo_sampling(
            high_confidence_data, max_pseudo_samples
        )
        
        # 4. Ajout aux données d'entraînement (simulation)
        self.pseudo_labeled_data.extend(pseudo_samples)
        
        # 5. Métriques de l'itération
        iteration_results = {
            'pseudo_labeled_count': len(pseudo_samples),
            'confidence_distribution': Counter([s['predicted_sentiment'] for s in pseudo_samples]),
            'avg_confidence': np.mean([s['confidence'] for s in pseudo_samples]),
            'class_distribution': Counter([s['predicted_sentiment'] for s in pseudo_samples]),
            'total_pseudo_samples': len(self.pseudo_labeled_data)
        }
        
        self.training_history.append(iteration_results)
        return iteration_results
    
    def _balanced_pseudo_sampling(self, high_confidence_data: pd.DataFrame, 
                                 max_samples: int) -> List[Dict[str, Any]]:
        """
        Échantillonnage équilibré des pseudo-labels.
        
        Args:
            high_confidence_data: Données à haute confiance
            max_samples: Nombre maximum d'échantillons
            
        Returns:
            Échantillons pseudo-étiquetés équilibrés
        """
        # Grouper par sentiment prédit
        grouped = high_confidence_data.groupby('predicted_sentiment')
        
        # Calculer le nombre d'échantillons par classe
        n_classes = len(grouped)
        samples_per_class = max_samples // n_classes
        
        pseudo_samples = []
        
        for sentiment, group in grouped:
            # Sélectionner les plus confiants de chaque classe
            group_sorted = group.sort_values('confidence', ascending=False)
            selected = group_sorted.head(samples_per_class)
            
            for _, row in selected.iterrows():
                pseudo_samples.append({
                    'text': row['text'],
                    'predicted_sentiment': row['predicted_sentiment'],
                    'confidence': row['confidence'],
                    'pseudo_labeled': True
                })
        
        return pseudo_samples
    
    def multi_iteration_training(self, labeled_data: pd.DataFrame,
                                unlabeled_data: pd.DataFrame,
                                n_iterations: int = 3,
                                samples_per_iteration: int = 200) -> Dict[str, Any]:
        """
        Entraînement semi-supervisé multi-itérations.
        
        Args:
            labeled_data: Données étiquetées initiales
            unlabeled_data: Pool de données non-étiquetées
            n_iterations: Nombre d'itérations
            samples_per_iteration: Échantillons par itération
            
        Returns:
            Résultats complets du training
        """
        self.logger.info(f"Début training semi-supervisé: {n_iterations} itérations")
        
        # Pool de données non-étiquetées (diminue à chaque itération)
        remaining_unlabeled = unlabeled_data.copy()
        total_pseudo_labeled = 0
        
        for iteration in range(n_iterations):
            self.logger.info(f"=== ITÉRATION {iteration + 1}/{n_iterations} ===")
            
            if len(remaining_unlabeled) == 0:
                self.logger.info("Plus de données non-étiquetées disponibles")
                break
            
            # Sous-échantillon pour cette itération
            iteration_sample_size = min(samples_per_iteration * 3, len(remaining_unlabeled))
            iteration_unlabeled = remaining_unlabeled.sample(n=iteration_sample_size, random_state=42)
            
            # Itération de self-training
            iteration_results = self.self_training_iteration(
                labeled_data, iteration_unlabeled, samples_per_iteration
            )
            
            # Mise à jour des statistiques
            total_pseudo_labeled += iteration_results['pseudo_labeled_count']
            
            # Supprimer les échantillons utilisés
            used_indices = iteration_unlabeled.index
            remaining_unlabeled = remaining_unlabeled.drop(used_indices)
            
            self.logger.info(f"Pseudo-labels ajoutés: {iteration_results['pseudo_labeled_count']}")
            self.logger.info(f"Total pseudo-labels: {total_pseudo_labeled}")
            self.logger.info(f"Données restantes: {len(remaining_unlabeled)}")
        
        # Résultats finaux
        final_results = {
            'n_iterations_completed': len(self.training_history),
            'total_pseudo_labeled': total_pseudo_labeled,
            'initial_labeled_size': len(labeled_data),
            'effective_training_size': len(labeled_data) + total_pseudo_labeled,
            'data_augmentation_ratio': total_pseudo_labeled / len(labeled_data),
            'iteration_history': self.training_history,
            'final_class_distribution': self._get_final_class_distribution()
        }
        
        return final_results
    
    def _get_final_class_distribution(self) -> Dict[str, int]:
        """Calcule la distribution finale des classes."""
        if not self.pseudo_labeled_data:
            return {}
        
        sentiments = [sample['predicted_sentiment'] for sample in self.pseudo_labeled_data]
        return dict(Counter(sentiments))
    
    def evaluate_pseudo_labeling_quality(self, validation_data: pd.DataFrame) -> Dict[str, float]:
        """
        Évalue la qualité du pseudo-labeling sur données de validation.
        
        Args:
            validation_data: Données avec vrais labels pour validation
            
        Returns:
            Métriques de qualité du pseudo-labeling
        """
        if not self.pseudo_labeled_data:
            return {'error': 'Aucune donnée pseudo-étiquetée disponible'}
        
        # Simuler la précision du pseudo-labeling
        # (Dans une vraie implémentation, comparer avec vrais labels)
        pseudo_confidences = [sample['confidence'] for sample in self.pseudo_labeled_data]
        
        quality_metrics = {
            'avg_pseudo_confidence': np.mean(pseudo_confidences),
            'min_pseudo_confidence': np.min(pseudo_confidences),
            'max_pseudo_confidence': np.max(pseudo_confidences),
            'std_pseudo_confidence': np.std(pseudo_confidences),
            'high_confidence_ratio': sum(1 for c in pseudo_confidences if c > 0.9) / len(pseudo_confidences)
        }
        
        return quality_metrics

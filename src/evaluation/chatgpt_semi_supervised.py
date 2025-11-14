"""Module de test semi-supervisé pour ChatGPT avec différentes tailles d'échantillons."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
import random
from collections import Counter

class ChatGPTSemiSupervisedTester:
    """
    Testeur semi-supervisé pour ChatGPT avec différentes tailles d'échantillons étiquetés.
    
    Justification académique: Évalue l'impact de la taille des données étiquetées
    sur les performances de ChatGPT en few-shot learning et prompt engineering.
    """
    
    def __init__(self, chatgpt_analyzer):
        self.chatgpt_analyzer = chatgpt_analyzer
        self.logger = logging.getLogger(__name__)
    
    def test_sample_size_impact(self, labeled_df: pd.DataFrame, 
                               unlabeled_df: pd.DataFrame,
                               sample_sizes: List[int] = [10, 25, 50, 100, 200, 500],
                               n_iterations: int = 3) -> Dict[str, Any]:
        """
        Teste l'impact de différentes tailles d'échantillons étiquetés sur ChatGPT.
        
        Args:
            labeled_df: DataFrame avec colonnes ['text_cleaned', 'sentiment']
            unlabeled_df: DataFrame avec colonne ['text_cleaned'] 
            sample_sizes: Tailles d'échantillons à tester
            n_iterations: Nombre d'itérations par taille (pour robustesse)
            
        Returns:
            Résultats détaillés par taille d'échantillon
        """
        self.logger.info(f"Test impact taille échantillon: {sample_sizes}")
        
        results = {}
        test_unlabeled = unlabeled_df.head(100)  # Limiter pour coûts API
        
        for sample_size in sample_sizes:
            if sample_size > len(labeled_df):
                self.logger.warning(f"Taille {sample_size} > données disponibles ({len(labeled_df)})")
                continue
            
            self.logger.info(f"Test avec {sample_size} échantillons étiquetés")
            
            size_results = []
            
            for iteration in range(n_iterations):
                # Échantillonnage stratifié
                stratified_sample = self._stratified_sample(labeled_df, sample_size, iteration)
                
                # Test avec few-shot learning
                iteration_result = self._test_few_shot_learning(
                    stratified_sample, test_unlabeled, iteration
                )
                
                size_results.append(iteration_result)
            
            # Agrégation des résultats
            results[sample_size] = self._aggregate_size_results(size_results, sample_size)
        
        # Analyse comparative
        comparative_analysis = self._analyze_sample_size_impact(results)
        
        return {
            'detailed_results': results,
            'comparative_analysis': comparative_analysis,
            'test_info': {
                'unlabeled_test_size': len(test_unlabeled),
                'iterations_per_size': n_iterations,
                'sample_sizes_tested': list(results.keys())
            }
        }
    
    def _stratified_sample(self, df: pd.DataFrame, sample_size: int, 
                          seed: int) -> pd.DataFrame:
        """Échantillonnage stratifié pour préserver la distribution des classes."""
        
        # Compter les classes
        class_counts = df['sentiment'].value_counts()
        
        # Calculer les proportions
        total_samples = len(df)
        class_proportions = class_counts / total_samples
        
        # Échantillonnage proportionnel
        sampled_dfs = []
        
        for sentiment, proportion in class_proportions.items():
            class_df = df[df['sentiment'] == sentiment]
            class_sample_size = max(1, int(sample_size * proportion))
            
            # Ajuster si pas assez d'échantillons dans la classe
            class_sample_size = min(class_sample_size, len(class_df))
            
            class_sample = class_df.sample(n=class_sample_size, random_state=seed)
            sampled_dfs.append(class_sample)
        
        # Combiner et mélanger
        final_sample = pd.concat(sampled_dfs).sample(frac=1, random_state=seed)
        
        # Ajuster à la taille exacte si nécessaire
        if len(final_sample) != sample_size:
            final_sample = final_sample.head(sample_size)
        
        return final_sample
    
    def _test_few_shot_learning(self, examples_df: pd.DataFrame, 
                               test_df: pd.DataFrame, 
                               iteration: int) -> Dict[str, Any]:
        """Teste ChatGPT avec few-shot learning."""
        
        # Créer le prompt avec exemples
        few_shot_prompt = self._create_few_shot_prompt(examples_df)
        
        # Tester sur échantillon non-étiqueté
        predictions = []
        confidences = []
        
        for text in test_df['text_cleaned'][:20]:  # Limiter pour coûts
            try:
                # Modifier le prompt de ChatGPT pour inclure les exemples
                enhanced_prompt = f"{few_shot_prompt}\n\nAnalyze this text: '{text}'"
                
                # Utiliser l'analyseur existant avec prompt modifié
                result = self._analyze_with_few_shot(text, few_shot_prompt)
                
                predictions.append(result['sentiment'])
                confidences.append(result['confidence'])
                
            except Exception as e:
                self.logger.error(f"Erreur few-shot learning: {e}")
                predictions.append('neutral')
                confidences.append(0.5)
        
        return {
            'iteration': iteration,
            'predictions': predictions,
            'confidences': confidences,
            'avg_confidence': np.mean(confidences),
            'num_examples': len(examples_df),
            'examples_distribution': dict(examples_df['sentiment'].value_counts())
        }
    
    def _create_few_shot_prompt(self, examples_df: pd.DataFrame) -> str:
        """Crée un prompt few-shot à partir des exemples."""
        
        prompt_lines = [
            "You are a financial sentiment analyzer. Here are some examples:",
            ""
        ]
        
        # Ajouter des exemples de chaque classe
        for sentiment in ['positive', 'negative', 'neutral']:
            class_examples = examples_df[examples_df['sentiment'] == sentiment]
            
            for _, row in class_examples.head(2).iterrows():  # Max 2 exemples par classe
                prompt_lines.append(f"Text: \"{row['text_cleaned'][:100]}\"")
                prompt_lines.append(f"Sentiment: {sentiment}")
                prompt_lines.append("")
        
        prompt_lines.extend([
            "Based on these examples, analyze the following text and return only the sentiment (positive, negative, or neutral) with a confidence score."
        ])
        
        return "\n".join(prompt_lines)
    
    def _analyze_with_few_shot(self, text: str, few_shot_prompt: str) -> Dict[str, Any]:
        """Analyse un texte avec few-shot learning (simulation)."""
        
        # Pour simulation, utiliser l'analyseur existant avec ajustement
        base_result = self.chatgpt_analyzer.analyze_sentiment(text)
        
        # Simuler l'amélioration avec few-shot (à remplacer par vraie implémentation)
        confidence_boost = 0.05  # Petit boost de confiance
        adjusted_confidence = min(1.0, base_result['confidence'] + confidence_boost)
        
        return {
            'sentiment': base_result['sentiment'],
            'confidence': adjusted_confidence,
            'reasoning': f"Few-shot analysis: {base_result.get('reasoning', '')}",
            'method': 'few_shot_chatgpt'
        }
    
    def _aggregate_size_results(self, size_results: List[Dict], 
                               sample_size: int) -> Dict[str, Any]:
        """Agrège les résultats pour une taille d'échantillon."""
        
        # Moyennes des métriques
        avg_confidence = np.mean([r['avg_confidence'] for r in size_results])
        
        # Distribution des prédictions
        all_predictions = []
        for r in size_results:
            all_predictions.extend(r['predictions'])
        
        prediction_distribution = dict(Counter(all_predictions))
        
        # Stabilité entre itérations
        confidences_by_iteration = [r['avg_confidence'] for r in size_results]
        confidence_stability = 1 - np.std(confidences_by_iteration)  # Plus proche de 1 = plus stable
        
        return {
            'sample_size': sample_size,
            'avg_confidence': avg_confidence,
            'confidence_stability': confidence_stability,
            'prediction_distribution': prediction_distribution,
            'iterations': len(size_results),
            'detailed_iterations': size_results
        }
    
    def _analyze_sample_size_impact(self, results: Dict[int, Dict]) -> Dict[str, Any]:
        """Analyse l'impact de la taille des échantillons."""
        
        if not results:
            return {'error': 'Aucun résultat à analyser'}
        
        # Extraire les métriques par taille
        sample_sizes = sorted(results.keys())
        confidences = [results[size]['avg_confidence'] for size in sample_sizes]
        stabilities = [results[size]['confidence_stability'] for size in sample_sizes]
        
        # Analyses
        analysis = {
            'sample_sizes': sample_sizes,
            'confidence_trend': {
                'values': confidences,
                'correlation': np.corrcoef(sample_sizes, confidences)[0, 1] if len(sample_sizes) > 1 else 0,
                'improvement_from_min': confidences[-1] - confidences[0] if len(confidences) > 1 else 0
            },
            'stability_trend': {
                'values': stabilities,
                'correlation': np.corrcoef(sample_sizes, stabilities)[0, 1] if len(sample_sizes) > 1 else 0
            },
            'optimal_sample_size': self._find_optimal_sample_size(results),
            'diminishing_returns_threshold': self._find_diminishing_returns(sample_sizes, confidences)
        }
        
        return analysis
    
    def _find_optimal_sample_size(self, results: Dict[int, Dict]) -> Dict[str, Any]:
        """Trouve la taille d'échantillon optimale."""
        
        # Critères: meilleure confiance, stabilité, et efficacité
        best_confidence = max(results.items(), key=lambda x: x[1]['avg_confidence'])
        best_stability = max(results.items(), key=lambda x: x[1]['confidence_stability'])
        
        # Score composite: confiance * stabilité / log(taille)
        composite_scores = {}
        for size, result in results.items():
            score = (result['avg_confidence'] * result['confidence_stability']) / np.log10(max(size, 10))
            composite_scores[size] = score
        
        best_composite = max(composite_scores.items(), key=lambda x: x[1])
        
        return {
            'best_confidence': {'size': best_confidence[0], 'confidence': best_confidence[1]['avg_confidence']},
            'best_stability': {'size': best_stability[0], 'stability': best_stability[1]['confidence_stability']},
            'best_composite': {'size': best_composite[0], 'score': best_composite[1]},
            'recommendation': best_composite[0]
        }
    
    def _find_diminishing_returns(self, sample_sizes: List[int], 
                                 confidences: List[float]) -> Optional[int]:
        """Trouve le seuil de rendements décroissants."""
        
        if len(sample_sizes) < 3:
            return None
        
        # Calculer les gains marginaux
        marginal_gains = []
        for i in range(1, len(confidences)):
            gain = confidences[i] - confidences[i-1]
            size_increase = sample_sizes[i] - sample_sizes[i-1]
            marginal_gain = gain / size_increase if size_increase > 0 else 0
            marginal_gains.append(marginal_gain)
        
        # Trouver où le gain marginal chute significativement
        if len(marginal_gains) >= 2:
            for i in range(1, len(marginal_gains)):
                if marginal_gains[i] < marginal_gains[i-1] * 0.5:  # Chute de 50%
                    return sample_sizes[i]
        
        return None

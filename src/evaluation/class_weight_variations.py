"""Module de test des variations de classification avec pondération des classes."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter

class ClassWeightVariationTester:
    """
    Testeur des variations de classification avec pondération des classes.
    
    Justification académique: Explore l'impact de différentes stratégies de pondération
    et de modifications de la classification sur les performances en sentiment financier.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def comprehensive_weight_variation_analysis(self, test_df: pd.DataFrame,
                                              analyzers: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyse complète des variations de pondération et classification.
        
        Args:
            test_df: Données de test avec colonnes ['text_cleaned', 'sentiment']
            analyzers: Dict des analyseurs à tester
            
        Returns:
            Analyse complète des variations de pondération
        """
        self.logger.info("=== ANALYSE VARIATIONS PONDÉRATION ET CLASSIFICATION ===")
        
        # 1. Test avec différentes pondérations de classes
        class_weight_results = self._test_class_weight_variations(test_df, analyzers)
        
        # 2. Test sans classe neutre
        no_neutral_results = self._test_without_neutral_class(test_df, analyzers)
        
        # 3. Test privilégiant positif/négatif vs neutre
        binary_focus_results = self._test_binary_focus_strategies(test_df, analyzers)
        
        # 4. Test avec métriques ciblées sur positif/négatif
        targeted_metrics = self._compute_targeted_metrics(test_df, analyzers)
        
        # 5. Analyse comparative
        comparative_analysis = self._analyze_variation_impact(
            class_weight_results, no_neutral_results, binary_focus_results
        )
        
        return {
            'class_weight_results': class_weight_results,
            'no_neutral_results': no_neutral_results,
            'binary_focus_results': binary_focus_results,
            'targeted_metrics': targeted_metrics,
            'comparative_analysis': comparative_analysis,
            'recommendations': self._generate_weight_recommendations(comparative_analysis)
        }
    
    def _test_class_weight_variations(self, test_df: pd.DataFrame,
                                    analyzers: Dict[str, Any]) -> Dict[str, Any]:
        """Teste différentes stratégies de pondération des classes."""
        
        # Calculer la distribution des classes
        class_distribution = dict(test_df['sentiment'].value_counts())
        total_samples = len(test_df)
        
        # Différentes stratégies de pondération
        weight_strategies = {
            'uniform': {cls: 1.0 for cls in class_distribution.keys()},
            'balanced': self._compute_balanced_weights(class_distribution),
            'inverse_frequency': self._compute_inverse_frequency_weights(class_distribution),
            'minority_focused': self._compute_minority_focused_weights(class_distribution),
            'sentiment_focused': self._compute_sentiment_focused_weights(class_distribution),
            'custom_financial': self._compute_financial_weights(class_distribution)
        }
        
        results = {}
        
        for strategy_name, weights in weight_strategies.items():
            self.logger.info(f"Test pondération: {strategy_name}")
            
            strategy_results = {}
            
            for analyzer_name, analyzer in analyzers.items():
                try:
                    # Tester l'analyseur avec pondération simulée
                    analyzer_result = self._test_analyzer_with_weights(
                        analyzer, test_df, weights, strategy_name
                    )
                    
                    strategy_results[analyzer_name] = analyzer_result
                    
                except Exception as e:
                    self.logger.error(f"Erreur {analyzer_name} avec {strategy_name}: {e}")
                    strategy_results[analyzer_name] = {'error': str(e)}
            
            results[strategy_name] = {
                'weights': weights,
                'analyzer_results': strategy_results
            }
        
        return results
    
    def _compute_balanced_weights(self, distribution: Dict[str, int]) -> Dict[str, float]:
        """Calcule les poids équilibrés (sklearn style)."""
        total_samples = sum(distribution.values())
        n_classes = len(distribution)
        
        weights = {}
        for class_label, count in distribution.items():
            weights[class_label] = total_samples / (n_classes * count)
        
        return weights
    
    def _compute_inverse_frequency_weights(self, distribution: Dict[str, int]) -> Dict[str, float]:
        """Calcule les poids inverse de fréquence."""
        total_samples = sum(distribution.values())
        
        weights = {}
        for class_label, count in distribution.items():
            weights[class_label] = total_samples / count
        
        # Normaliser
        weight_sum = sum(weights.values())
        for class_label in weights:
            weights[class_label] = weights[class_label] / weight_sum * len(weights)
        
        return weights
    
    def _compute_minority_focused_weights(self, distribution: Dict[str, int]) -> Dict[str, float]:
        """Pondération axée sur les classes minoritaires."""
        minority_class = min(distribution, key=distribution.get)
        majority_class = max(distribution, key=distribution.get)
        
        weights = {}
        minority_count = distribution[minority_class]
        
        for class_label, count in distribution.items():
            if class_label == minority_class:
                weights[class_label] = 3.0  # Boost important pour minorité
            elif class_label == majority_class:
                weights[class_label] = 0.5  # Réduction pour majorité
            else:
                weights[class_label] = 1.5  # Boost modéré pour classe intermédiaire
        
        return weights
    
    def _compute_sentiment_focused_weights(self, distribution: Dict[str, int]) -> Dict[str, float]:
        """Pondération axée sur les sentiments positif/négatif vs neutre."""
        weights = {}
        
        for class_label in distribution.keys():
            if class_label == 'neutral':
                weights[class_label] = 0.5  # Réduire l'importance du neutre
            else:
                weights[class_label] = 2.0  # Augmenter positif/négatif
        
        return weights
    
    def _compute_financial_weights(self, distribution: Dict[str, int]) -> Dict[str, float]:
        """Pondération spécifique au domaine financier."""
        weights = {}
        
        for class_label in distribution.keys():
            if class_label == 'negative':
                weights[class_label] = 3.0  # Très important en finance (risques)
            elif class_label == 'positive':
                weights[class_label] = 2.0  # Important (opportunités)
            else:  # neutral
                weights[class_label] = 1.0  # Standard
        
        return weights
    
    def _test_analyzer_with_weights(self, analyzer, test_df: pd.DataFrame,
                                   weights: Dict[str, float],
                                   strategy_name: str) -> Dict[str, Any]:
        """Teste un analyseur avec pondération des classes."""
        
        predictions = []
        weighted_confidences = []
        
        for text in test_df['text_cleaned']:
            result = analyzer.analyze_sentiment(text)
            predicted_sentiment = result['sentiment']
            base_confidence = result.get('confidence', 0.5)
            
            # Appliquer la pondération à la confiance
            class_weight = weights.get(predicted_sentiment, 1.0)
            weighted_confidence = self._apply_weight_to_confidence(base_confidence, class_weight)
            
            predictions.append(predicted_sentiment)
            weighted_confidences.append(weighted_confidence)
        
        # Calculer les métriques
        metrics = classification_report(
            test_df['sentiment'].tolist(),
            predictions,
            output_dict=True,
            zero_division=0
        )
        
        # Calculer les métriques pondérées custom
        weighted_metrics = self._compute_custom_weighted_metrics(
            test_df['sentiment'].tolist(), predictions, weights
        )
        
        return {
            'predictions': predictions,
            'weighted_confidences': weighted_confidences,
            'standard_metrics': metrics,
            'weighted_metrics': weighted_metrics,
            'avg_weighted_confidence': np.mean(weighted_confidences),
            'strategy': strategy_name
        }
    
    def _apply_weight_to_confidence(self, base_confidence: float, 
                                   class_weight: float) -> float:
        """Applique la pondération à la confiance de prédiction."""
        
        # Transformation logarithmique pour éviter les valeurs extrêmes
        weight_factor = np.log(class_weight + 1) / np.log(2)  # Normalisation douce
        
        # Ajuster la confiance
        if class_weight > 1.0:
            # Augmenter la confiance pour les classes importantes
            adjusted_confidence = base_confidence + (1 - base_confidence) * (weight_factor - 1) * 0.2
        else:
            # Diminuer la confiance pour les classes moins importantes
            adjusted_confidence = base_confidence * (1 - (1 - weight_factor) * 0.3)
        
        return max(0.0, min(1.0, adjusted_confidence))
    
    def _compute_custom_weighted_metrics(self, y_true: List[str], 
                                       y_pred: List[str],
                                       weights: Dict[str, float]) -> Dict[str, float]:
        """Calcule des métriques avec pondération custom."""
        
        # Calculer les métriques pondérées manuellement
        correct_predictions = 0
        total_weight = 0
        weighted_errors = 0
        
        for true_label, pred_label in zip(y_true, y_pred):
            class_weight = weights.get(true_label, 1.0)
            total_weight += class_weight
            
            if true_label == pred_label:
                correct_predictions += class_weight
            else:
                weighted_errors += class_weight
        
        weighted_accuracy = correct_predictions / total_weight if total_weight > 0 else 0
        weighted_error_rate = weighted_errors / total_weight if total_weight > 0 else 0
        
        return {
            'weighted_accuracy': weighted_accuracy,
            'weighted_error_rate': weighted_error_rate,
            'total_weight': total_weight
        }
    
    def _test_without_neutral_class(self, test_df: pd.DataFrame,
                                   analyzers: Dict[str, Any]) -> Dict[str, Any]:
        """Teste en supprimant la classe neutre."""
        
        # Filtrer les données sans neutral
        binary_df = test_df[test_df['sentiment'] != 'neutral'].copy()
        
        if len(binary_df) == 0:
            return {'error': 'Aucune donnée non-neutre disponible'}
        
        self.logger.info(f"Test sans neutre: {len(binary_df)} échantillons (vs {len(test_df)} originaux)")
        
        results = {}
        
        for analyzer_name, analyzer in analyzers.items():
            try:
                predictions = []
                confidences = []
                
                for text in binary_df['text_cleaned']:
                    result = analyzer.analyze_sentiment(text)
                    
                    # Remapper les prédictions neutres vers la classe la plus proche
                    predicted_sentiment = result['sentiment']
                    if predicted_sentiment == 'neutral':
                        # Stratégie: assigner à positive par défaut (conservateur en finance)
                        predicted_sentiment = 'positive'
                    
                    predictions.append(predicted_sentiment)
                    confidences.append(result.get('confidence', 0.5))
                
                # Métriques binaires
                binary_metrics = classification_report(
                    binary_df['sentiment'].tolist(),
                    predictions,
                    output_dict=True,
                    zero_division=0
                )
                
                results[analyzer_name] = {
                    'predictions': predictions,
                    'confidences': confidences,
                    'metrics': binary_metrics,
                    'original_size': len(test_df),
                    'binary_size': len(binary_df),
                    'size_reduction': 1 - (len(binary_df) / len(test_df))
                }
                
            except Exception as e:
                self.logger.error(f"Erreur test binaire {analyzer_name}: {e}")
                results[analyzer_name] = {'error': str(e)}
        
        return results
    
    def _test_binary_focus_strategies(self, test_df: pd.DataFrame,
                                    analyzers: Dict[str, Any]) -> Dict[str, Any]:
        """Teste des stratégies privilégiant positif/négatif vs neutre."""
        
        strategies = {
            'binary_vs_neutral': self._convert_to_binary_vs_neutral,
            'sentiment_strength': self._focus_on_sentiment_strength,
            'financial_relevance': self._focus_on_financial_relevance
        }
        
        results = {}
        
        for strategy_name, conversion_func in strategies.items():
            self.logger.info(f"Test stratégie binaire: {strategy_name}")
            
            strategy_results = {}
            
            for analyzer_name, analyzer in analyzers.items():
                try:
                    # Convertir les prédictions selon la stratégie
                    converted_predictions = []
                    converted_true_labels = []
                    
                    for i, text in enumerate(test_df['text_cleaned']):
                        result = analyzer.analyze_sentiment(text)
                        true_label = test_df.iloc[i]['sentiment']
                        
                        # Appliquer la conversion
                        converted_pred = conversion_func(result['sentiment'], result.get('confidence', 0.5))
                        converted_true = conversion_func(true_label, 1.0)  # Confiance max pour vrai label
                        
                        converted_predictions.append(converted_pred)
                        converted_true_labels.append(converted_true)
                    
                    # Calculer les métriques
                    converted_metrics = classification_report(
                        converted_true_labels,
                        converted_predictions,
                        output_dict=True,
                        zero_division=0
                    )
                    
                    strategy_results[analyzer_name] = {
                        'converted_predictions': converted_predictions,
                        'converted_true_labels': converted_true_labels,
                        'metrics': converted_metrics,
                        'conversion_distribution': dict(Counter(converted_predictions))
                    }
                    
                except Exception as e:
                    self.logger.error(f"Erreur {analyzer_name} stratégie {strategy_name}: {e}")
                    strategy_results[analyzer_name] = {'error': str(e)}
            
            results[strategy_name] = strategy_results
        
        return results
    
    def _convert_to_binary_vs_neutral(self, sentiment: str, confidence: float) -> str:
        """Convertit en classification binaire: sentiment vs neutre."""
        return 'sentiment' if sentiment in ['positive', 'negative'] else 'neutral'
    
    def _focus_on_sentiment_strength(self, sentiment: str, confidence: float) -> str:
        """Focus sur la force du sentiment."""
        if sentiment == 'neutral' or confidence < 0.6:
            return 'weak_sentiment'
        else:
            return 'strong_sentiment'
    
    def _focus_on_financial_relevance(self, sentiment: str, confidence: float) -> str:
        """Focus sur la relevance financière."""
        if sentiment == 'negative':
            return 'financial_risk'  # Important en finance
        elif sentiment == 'positive' and confidence > 0.7:
            return 'financial_opportunity'
        else:
            return 'financial_neutral'
    
    def _compute_targeted_metrics(self, test_df: pd.DataFrame,
                                analyzers: Dict[str, Any]) -> Dict[str, Any]:
        """Calcule des métriques ciblées sur positif/négatif."""
        
        results = {}
        
        for analyzer_name, analyzer in analyzers.items():
            try:
                predictions = []
                
                for text in test_df['text_cleaned']:
                    result = analyzer.analyze_sentiment(text)
                    predictions.append(result['sentiment'])
                
                # Métriques ciblées
                targeted_metrics = {}
                
                # 1. Performance sur positif seulement
                pos_indices = [i for i, label in enumerate(test_df['sentiment']) if label == 'positive']
                if pos_indices:
                    pos_predictions = [predictions[i] for i in pos_indices]
                    pos_accuracy = sum(1 for pred in pos_predictions if pred == 'positive') / len(pos_predictions)
                    targeted_metrics['positive_recall'] = pos_accuracy
                
                # 2. Performance sur négatif seulement
                neg_indices = [i for i, label in enumerate(test_df['sentiment']) if label == 'negative']
                if neg_indices:
                    neg_predictions = [predictions[i] for i in neg_indices]
                    neg_accuracy = sum(1 for pred in neg_predictions if pred == 'negative') / len(neg_predictions)
                    targeted_metrics['negative_recall'] = neg_accuracy
                
                # 3. Capacité à distinguer sentiment vs neutre
                sentiment_indices = [i for i, label in enumerate(test_df['sentiment']) if label != 'neutral']
                if sentiment_indices:
                    sentiment_predictions = [predictions[i] for i in sentiment_indices]
                    sentiment_detected = sum(1 for pred in sentiment_predictions if pred != 'neutral')
                    targeted_metrics['sentiment_detection_rate'] = sentiment_detected / len(sentiment_predictions)
                
                # 4. Précision sur classes non-neutres
                non_neutral_predictions = [pred for pred in predictions if pred != 'neutral']
                non_neutral_true = [test_df.iloc[i]['sentiment'] for i, pred in enumerate(predictions) if pred != 'neutral']
                
                if non_neutral_predictions:
                    non_neutral_correct = sum(1 for true, pred in zip(non_neutral_true, non_neutral_predictions) if true == pred)
                    targeted_metrics['non_neutral_precision'] = non_neutral_correct / len(non_neutral_predictions)
                
                results[analyzer_name] = targeted_metrics
                
            except Exception as e:
                self.logger.error(f"Erreur métriques ciblées {analyzer_name}: {e}")
                results[analyzer_name] = {'error': str(e)}
        
        return results
    
    def _analyze_variation_impact(self, class_weight_results: Dict,
                                no_neutral_results: Dict,
                                binary_focus_results: Dict) -> Dict[str, Any]:
        """Analyse l'impact des différentes variations."""
        
        analysis = {
            'best_weight_strategy': self._find_best_weight_strategy(class_weight_results),
            'no_neutral_impact': self._analyze_no_neutral_impact(no_neutral_results),
            'binary_strategy_comparison': self._compare_binary_strategies(binary_focus_results),
            'overall_insights': self._generate_variation_insights(
                class_weight_results, no_neutral_results, binary_focus_results
            )
        }
        
        return analysis
    
    def _find_best_weight_strategy(self, class_weight_results: Dict) -> Dict[str, Any]:
        """Trouve la meilleure stratégie de pondération."""
        
        if not class_weight_results:
            return {'error': 'Aucun résultat de pondération'}
        
        strategy_scores = {}
        
        for strategy_name, strategy_data in class_weight_results.items():
            analyzer_results = strategy_data.get('analyzer_results', {})
            
            # Calculer le score moyen F1 pour cette stratégie
            f1_scores = []
            for analyzer_name, analyzer_data in analyzer_results.items():
                if 'standard_metrics' in analyzer_data:
                    f1_score = analyzer_data['standard_metrics'].get('weighted avg', {}).get('f1-score', 0)
                    f1_scores.append(f1_score)
            
            if f1_scores:
                strategy_scores[strategy_name] = np.mean(f1_scores)
        
        if strategy_scores:
            best_strategy = max(strategy_scores, key=strategy_scores.get)
            return {
                'best_strategy': best_strategy,
                'best_score': strategy_scores[best_strategy],
                'all_scores': strategy_scores,
                'improvement_ranking': sorted(strategy_scores.items(), key=lambda x: x[1], reverse=True)
            }
        
        return {'error': 'Impossible de calculer les scores de stratégie'}
    
    def _analyze_no_neutral_impact(self, no_neutral_results: Dict) -> Dict[str, Any]:
        """Analyse l'impact de la suppression de la classe neutre."""
        
        if not no_neutral_results:
            return {'error': 'Aucun résultat sans neutre'}
        
        impact_analysis = {}
        
        for analyzer_name, results in no_neutral_results.items():
            if 'error' in results:
                continue
            
            # Analyser l'amélioration des performances binaires
            binary_f1 = results.get('metrics', {}).get('weighted avg', {}).get('f1-score', 0)
            size_reduction = results.get('size_reduction', 0)
            
            impact_analysis[analyzer_name] = {
                'binary_f1_score': binary_f1,
                'data_reduction': size_reduction,
                'trade_off_score': binary_f1 * (1 - size_reduction)  # Score pondéré par la perte de données
            }
        
        # Analyser si c'est bénéfique globalement
        if impact_analysis:
            avg_binary_f1 = np.mean([data['binary_f1_score'] for data in impact_analysis.values()])
            avg_reduction = np.mean([data['data_reduction'] for data in impact_analysis.values()])
            
            recommendation = "RECOMMANDÉ" if avg_binary_f1 > 0.8 and avg_reduction < 0.7 else "NON RECOMMANDÉ"
            
            return {
                'analyzer_impacts': impact_analysis,
                'average_binary_f1': avg_binary_f1,
                'average_data_reduction': avg_reduction,
                'recommendation': recommendation
            }
        
        return {'error': 'Analyse insuffisante'}
    
    def _compare_binary_strategies(self, binary_focus_results: Dict) -> Dict[str, Any]:
        """Compare les stratégies de focus binaire."""
        
        if not binary_focus_results:
            return {'error': 'Aucun résultat de stratégie binaire'}
        
        strategy_comparison = {}
        
        for strategy_name, strategy_results in binary_focus_results.items():
            strategy_f1_scores = []
            
            for analyzer_name, analyzer_results in strategy_results.items():
                if 'metrics' in analyzer_results:
                    f1_score = analyzer_results['metrics'].get('weighted avg', {}).get('f1-score', 0)
                    strategy_f1_scores.append(f1_score)
            
            if strategy_f1_scores:
                strategy_comparison[strategy_name] = {
                    'avg_f1_score': np.mean(strategy_f1_scores),
                    'std_f1_score': np.std(strategy_f1_scores),
                    'analyzer_count': len(strategy_f1_scores)
                }
        
        # Trouver la meilleure stratégie binaire
        if strategy_comparison:
            best_binary_strategy = max(strategy_comparison, key=lambda x: strategy_comparison[x]['avg_f1_score'])
            
            return {
                'strategy_scores': strategy_comparison,
                'best_strategy': best_binary_strategy,
                'best_score': strategy_comparison[best_binary_strategy]['avg_f1_score']
            }
        
        return {'error': 'Comparaison impossible'}
    
    def _generate_variation_insights(self, class_weight_results: Dict,
                                   no_neutral_results: Dict,
                                   binary_focus_results: Dict) -> List[str]:
        """Génère des insights sur les variations testées."""
        
        insights = []
        
        # Insights sur pondération
        if class_weight_results:
            best_weight = self._find_best_weight_strategy(class_weight_results)
            if 'best_strategy' in best_weight:
                insights.append(f"🎯 Meilleure pondération: {best_weight['best_strategy']} (F1={best_weight['best_score']:.3f})")
        
        # Insights sur suppression neutre
        if no_neutral_results:
            no_neutral_impact = self._analyze_no_neutral_impact(no_neutral_results)
            if 'recommendation' in no_neutral_impact:
                insights.append(f"🔄 Suppression classe neutre: {no_neutral_impact['recommendation']}")
        
        # Insights sur stratégies binaires
        if binary_focus_results:
            binary_comparison = self._compare_binary_strategies(binary_focus_results)
            if 'best_strategy' in binary_comparison:
                insights.append(f"⚖️ Meilleure stratégie binaire: {binary_comparison['best_strategy']}")
        
        if not insights:
            insights.append("ℹ️ Analyse insuffisante pour générer des insights")
        
        return insights
    
    def _generate_weight_recommendations(self, comparative_analysis: Dict) -> str:
        """Génère des recommandations basées sur l'analyse comparative."""
        
        lines = [
            "RECOMMANDATIONS POUR LA PONDÉRATION ET CLASSIFICATION",
            "=" * 60,
            ""
        ]
        
        # Recommandations pondération
        best_weight = comparative_analysis.get('best_weight_strategy', {})
        if 'best_strategy' in best_weight:
            lines.extend([
                f"🎯 PONDÉRATION RECOMMANDÉE: {best_weight['best_strategy'].upper()}",
                f"📈 Performance: F1-Score = {best_weight['best_score']:.3f}",
                ""
            ])
        
        # Recommandations classe neutre
        no_neutral = comparative_analysis.get('no_neutral_impact', {})
        if 'recommendation' in no_neutral:
            lines.extend([
                f"🔄 SUPPRESSION CLASSE NEUTRE: {no_neutral['recommendation']}",
                f"📊 F1-Score binaire moyen: {no_neutral.get('average_binary_f1', 0):.3f}",
                f"📉 Réduction données: {no_neutral.get('average_data_reduction', 0):.1%}",
                ""
            ])
        
        # Recommandations stratégies binaires
        binary_strat = comparative_analysis.get('binary_strategy_comparison', {})
        if 'best_strategy' in binary_strat:
            lines.extend([
                f"⚖️ MEILLEURE STRATÉGIE BINAIRE: {binary_strat['best_strategy'].upper()}",
                f"🎯 Performance: F1-Score = {binary_strat['best_score']:.3f}",
                ""
            ])
        
        # Insights généraux
        insights = comparative_analysis.get('overall_insights', [])
        if insights:
            lines.extend([
                "💡 INSIGHTS CLÉS:",
                "-" * 20
            ])
            for insight in insights:
                lines.append(f"  {insight}")
        
        return "\n".join(lines)

"""Module de tests de robustesse pour l'analyse de sentiment financier."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
import random
import re
from collections import Counter

class FinancialRobustnessTester:
    """
    Testeur de robustesse pour modèles d'analyse de sentiment financier.
    
    Justification: Les modèles financiers doivent résister aux variations
    de formulation et tentatives de manipulation. Ces tests évaluent
    la stabilité sous différents types de perturbations.
    """
    
    def __init__(self, hybrid_analyzer):
        """
        Initialise le testeur de robustesse.
        
        Args:
            hybrid_analyzer: Analyseur hybride à tester
        """
        self.analyzer = hybrid_analyzer
        self.logger = logging.getLogger(__name__)
        
        # Dictionnaires de synonymes financiers
        self.financial_synonyms = {
            'profit': ['earnings', 'income', 'gains', 'revenue'],
            'loss': ['deficit', 'shortfall', 'decline', 'decrease'],
            'growth': ['expansion', 'increase', 'rise', 'improvement'],
            'company': ['corporation', 'firm', 'business', 'enterprise'],
            'market': ['marketplace', 'sector', 'industry', 'economy']
        }
        
        # Mots de négation pour tests d'inversion
        self.negation_words = ['not', 'no', 'never', 'none', 'neither', 'without']
        
    def adversarial_synonym_attack(self, texts: List[str], 
                                  attack_ratio: float = 0.3) -> Dict[str, Any]:
        """
        Test d'attaque par substitution de synonymes.
        
        Args:
            texts: Textes originaux à tester
            attack_ratio: Proportion de mots à remplacer
            
        Returns:
            Résultats de robustesse aux synonymes
        """
        self.logger.info(f"Test adversarial synonymes sur {len(texts)} textes")
        
        original_predictions = []
        adversarial_predictions = []
        successful_attacks = 0
        
        for text in texts:
            # Prédiction originale
            original_result = self.analyzer.analyze_sentiment(text)
            original_sentiment = original_result['sentiment']
            original_predictions.append(original_sentiment)
            
            # Génération du texte adversarial
            adversarial_text = self._generate_synonym_adversarial(text, attack_ratio)
            
            # Prédiction adversariale
            adversarial_result = self.analyzer.analyze_sentiment(adversarial_text)
            adversarial_sentiment = adversarial_result['sentiment']
            adversarial_predictions.append(adversarial_sentiment)
            
            # Compter les attaques réussies
            if original_sentiment != adversarial_sentiment:
                successful_attacks += 1
        
        # Calcul des métriques de robustesse
        robustness_metrics = {
            'total_tests': len(texts),
            'successful_attacks': successful_attacks,
            'attack_success_rate': successful_attacks / len(texts),
            'robustness_score': 1 - (successful_attacks / len(texts)),
            'original_distribution': Counter(original_predictions),
            'adversarial_distribution': Counter(adversarial_predictions),
            'flipped_predictions': successful_attacks
        }
        
        return robustness_metrics
    
    def _generate_synonym_adversarial(self, text: str, attack_ratio: float) -> str:
        """
        Génère un texte adversarial par substitution de synonymes.
        
        Args:
            text: Texte original
            attack_ratio: Proportion de mots à remplacer
            
        Returns:
            Texte adversarial
        """
        words = text.lower().split()
        modified_words = []
        modifications_made = 0
        max_modifications = int(len(words) * attack_ratio)
        
        for word in words:
            # Nettoyer le mot (supprimer ponctuation)
            clean_word = re.sub(r'[^\w]', '', word)
            
            # Vérifier si le mot a des synonymes et si on peut encore modifier
            if (clean_word in self.financial_synonyms and 
                modifications_made < max_modifications and 
                random.random() < attack_ratio):
                
                # Choisir un synonyme aléatoire
                synonyms = self.financial_synonyms[clean_word]
                chosen_synonym = random.choice(synonyms)
                modified_words.append(chosen_synonym)
                modifications_made += 1
            else:
                modified_words.append(word)
        
        return ' '.join(modified_words)
    
    def character_perturbation_test(self, texts: List[str], 
                                   perturbation_rate: float = 0.1) -> Dict[str, Any]:
        """
        Test de robustesse aux perturbations de caractères.
        
        Args:
            texts: Textes à tester
            perturbation_rate: Taux de perturbation des caractères
            
        Returns:
            Résultats de robustesse aux perturbations
        """
        self.logger.info(f"Test perturbations caractères sur {len(texts)} textes")
        
        original_predictions = []
        perturbed_predictions = []
        successful_perturbations = 0
        
        for text in texts:
            # Prédiction originale
            original_result = self.analyzer.analyze_sentiment(text)
            original_sentiment = original_result['sentiment']
            original_predictions.append(original_sentiment)
            
            # Génération du texte perturbé
            perturbed_text = self._add_character_noise(text, perturbation_rate)
            
            # Prédiction sur texte perturbé
            perturbed_result = self.analyzer.analyze_sentiment(perturbed_text)
            perturbed_sentiment = perturbed_result['sentiment']
            perturbed_predictions.append(perturbed_sentiment)
            
            # Compter les changements de prédiction
            if original_sentiment != perturbed_sentiment:
                successful_perturbations += 1
        
        # Métriques de robustesse
        perturbation_metrics = {
            'total_tests': len(texts),
            'prediction_changes': successful_perturbations,
            'sensitivity_rate': successful_perturbations / len(texts),
            'robustness_score': 1 - (successful_perturbations / len(texts)),
            'original_distribution': Counter(original_predictions),
            'perturbed_distribution': Counter(perturbed_predictions)
        }
        
        return perturbation_metrics
    
    def _add_character_noise(self, text: str, noise_rate: float) -> str:
        """
        Ajoute du bruit au niveau des caractères.
        
        Args:
            text: Texte original
            noise_rate: Taux de bruit
            
        Returns:
            Texte avec bruit
        """
        chars = list(text)
        n_perturbations = int(len(chars) * noise_rate)
        
        # Indices aléatoires pour perturbations
        perturbation_indices = random.sample(range(len(chars)), 
                                           min(n_perturbations, len(chars)))
        
        for idx in perturbation_indices:
            if chars[idx].isalpha():
                # Types de perturbations
                perturbation_type = random.choice(['swap', 'delete', 'insert'])
                
                if perturbation_type == 'swap' and idx < len(chars) - 1:
                    # Échanger avec le caractère suivant
                    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
                elif perturbation_type == 'delete':
                    # Supprimer le caractère
                    chars[idx] = ''
                elif perturbation_type == 'insert':
                    # Insérer un caractère aléatoire
                    chars[idx] = chars[idx] + random.choice('abcdefghijklmnopqrstuvwxyz')
        
        return ''.join(chars)
    
    def imbalanced_class_robustness(self, texts: List[str], sentiments: List[str],
                                   imbalance_ratios: List[float] = [0.1, 0.3, 0.5]) -> Dict[str, Any]:
        """
        Test de robustesse sur données déséquilibrées.
        
        Args:
            texts: Textes de test
            sentiments: Vrais sentiments
            imbalance_ratios: Ratios de déséquilibre à tester
            
        Returns:
            Résultats de robustesse aux déséquilibres
        """
        self.logger.info("Test robustesse données déséquilibrées")
        
        # Créer DataFrame pour manipulation
        df = pd.DataFrame({'text': texts, 'sentiment': sentiments})
        original_distribution = Counter(sentiments)
        
        imbalance_results = {}
        
        for ratio in imbalance_ratios:
            self.logger.info(f"Test avec ratio minority class: {ratio}")
            
            # Créer échantillon déséquilibré
            imbalanced_df = self._create_imbalanced_sample(df, ratio)
            
            # Prédictions sur échantillon déséquilibré
            predictions = []
            for text in imbalanced_df['text']:
                result = self.analyzer.analyze_sentiment(text)
                predictions.append(result['sentiment'])
            
            # Métriques par classe
            true_labels = imbalanced_df['sentiment'].tolist()
            
            # Calcul F1-score par classe
            from sklearn.metrics import classification_report
            try:
                class_metrics = classification_report(
                    true_labels, predictions, output_dict=True, zero_division=0
                )
                
                imbalance_results[f'ratio_{ratio}'] = {
                    'sample_size': len(imbalanced_df),
                    'class_distribution': Counter(true_labels),
                    'predictions_distribution': Counter(predictions),
                    'macro_f1': class_metrics['macro avg']['f1-score'],
                    'weighted_f1': class_metrics['weighted avg']['f1-score'],
                    'per_class_f1': {
                        label: metrics['f1-score'] 
                        for label, metrics in class_metrics.items() 
                        if label not in ['accuracy', 'macro avg', 'weighted avg']
                    }
                }
            except Exception as e:
                self.logger.error(f"Erreur calcul métriques ratio {ratio}: {e}")
                imbalance_results[f'ratio_{ratio}'] = {'error': str(e)}
        
        return imbalance_results
    
    def _create_imbalanced_sample(self, df: pd.DataFrame, 
                                 minority_ratio: float) -> pd.DataFrame:
        """
        Crée un échantillon déséquilibré.
        
        Args:
            df: DataFrame original
            minority_ratio: Ratio de la classe minoritaire
            
        Returns:
            DataFrame déséquilibré
        """
        # Identifier les classes
        class_counts = df['sentiment'].value_counts()
        majority_class = class_counts.index[0]
        minority_classes = class_counts.index[1:]
        
        # Calculer les tailles d'échantillon
        total_sample_size = 200  # Taille fixe pour les tests
        minority_size = int(total_sample_size * minority_ratio)
        majority_size = total_sample_size - minority_size
        
        # Échantillonner
        majority_sample = df[df['sentiment'] == majority_class].sample(
            n=min(majority_size, len(df[df['sentiment'] == majority_class])),
            random_state=42
        )
        
        minority_sample = pd.DataFrame()
        for minority_class in minority_classes:
            class_df = df[df['sentiment'] == minority_class]
            if len(class_df) > 0:
                sample_size = minority_size // len(minority_classes)
                class_sample = class_df.sample(
                    n=min(sample_size, len(class_df)),
                    random_state=42
                )
                minority_sample = pd.concat([minority_sample, class_sample])
        
        return pd.concat([majority_sample, minority_sample]).sample(frac=1, random_state=42)
    
    def comprehensive_robustness_evaluation(self, test_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Évaluation complète de robustesse.
        
        Args:
            test_data: Données de test (colonnes: text, sentiment)
            
        Returns:
            Rapport complet de robustesse
        """
        self.logger.info("=== ÉVALUATION COMPLÈTE DE ROBUSTESSE ===")
        
        texts = test_data['text'].tolist()
        sentiments = test_data['sentiment'].tolist()
        
        # 1. Test adversarial synonymes
        synonym_results = self.adversarial_synonym_attack(texts[:100])  # Limiter pour performance
        
        # 2. Test perturbations caractères
        perturbation_results = self.character_perturbation_test(texts[:100])
        
        # 3. Test données déséquilibrées
        imbalance_results = self.imbalanced_class_robustness(texts, sentiments)
        
        # 4. Score de robustesse global
        overall_robustness = {
            'synonym_robustness': synonym_results.get('robustness_score', 0),
            'perturbation_robustness': perturbation_results.get('robustness_score', 0),
            'imbalance_robustness': np.mean([
                result.get('weighted_f1', 0) 
                for result in imbalance_results.values() 
                if isinstance(result, dict) and 'weighted_f1' in result
            ])
        }
        
        overall_score = np.mean(list(overall_robustness.values()))
        
        return {
            'overall_robustness_score': overall_score,
            'robustness_breakdown': overall_robustness,
            'synonym_attack_results': synonym_results,
            'perturbation_results': perturbation_results,
            'imbalance_results': imbalance_results,
            'robustness_assessment': self._assess_robustness_level(overall_score)
        }
    
    def _assess_robustness_level(self, score: float) -> str:
        """Évalue le niveau de robustesse."""
        if score >= 0.9:
            return "EXCELLENTE - Très robuste aux perturbations"
        elif score >= 0.8:
            return "BONNE - Robustesse satisfaisante"
        elif score >= 0.7:
            return "CORRECTE - Robustesse modérée"
        else:
            return "FAIBLE - Amélioration de robustesse nécessaire"
    
    def text_perturbation_test(self, texts: List[str], perturbation_types: List[str] = None) -> Dict[str, Any]:
        """
        Test de robustesse aux perturbations de texte.
        
        Args:
            texts: Liste des textes à tester
            perturbation_types: Types de perturbations ['typo', 'case_change', 'noise']
            
        Returns:
            Résultats de robustesse aux perturbations
        """
        if perturbation_types is None:
            perturbation_types = ['typo', 'case_change']
        
        self.logger.info(f"Test de perturbations sur {len(texts)} textes")
        
        results = {}
        overall_robustness_scores = []
        
        for perturbation_type in perturbation_types:
            self.logger.info(f"  Test de perturbation: {perturbation_type}")
            
            original_predictions = []
            perturbed_predictions = []
            successful_attacks = 0
            
            for text in texts:
                try:
                    # Prédiction originale
                    original_result = self.analyzer.analyze_sentiment(text)
                    original_sentiment = original_result['sentiment']
                    original_predictions.append(original_sentiment)
                    
                    # Génération du texte perturbé
                    if perturbation_type == 'typo':
                        perturbed_text = self._add_typos(text)
                    elif perturbation_type == 'case_change':
                        perturbed_text = self._change_case_randomly(text)
                    elif perturbation_type == 'noise':
                        perturbed_text = self._add_character_noise(text, 0.1)
                    else:
                        perturbed_text = text
                    
                    # Prédiction sur texte perturbé
                    perturbed_result = self.analyzer.analyze_sentiment(perturbed_text)
                    perturbed_sentiment = perturbed_result['sentiment']
                    perturbed_predictions.append(perturbed_sentiment)
                    
                    # Compter les attaques réussies
                    if original_sentiment != perturbed_sentiment:
                        successful_attacks += 1
                        
                except Exception as e:
                    self.logger.error(f"Erreur lors du test {perturbation_type}: {e}")
                    continue
            
            # Calcul des métriques pour ce type de perturbation
            if len(texts) > 0:
                robustness_score = 1 - (successful_attacks / len(texts))
                overall_robustness_scores.append(robustness_score)
                
                results[f"{perturbation_type}_robustness"] = robustness_score
                results[f"{perturbation_type}_attack_success_rate"] = successful_attacks / len(texts)
                results[f"{perturbation_type}_successful_attacks"] = successful_attacks
        
        # Robustesse globale
        if overall_robustness_scores:
            results['overall_robustness'] = np.mean(overall_robustness_scores)
        else:
            results['overall_robustness'] = 0.0
        
        results['total_tests'] = len(texts)
        results['perturbation_types_tested'] = perturbation_types
        
        return results
    
    def _add_typos(self, text: str, typo_rate: float = 0.05) -> str:
        """Ajoute des fautes de frappe au texte."""
        words = text.split()
        n_typos = max(1, int(len(words) * typo_rate))
        
        # Choisir des mots aléatoires pour ajouter des typos
        typo_indices = random.sample(range(len(words)), min(n_typos, len(words)))
        
        for idx in typo_indices:
            word = words[idx]
            if len(word) > 2:  # Seulement pour les mots de plus de 2 caractères
                # Types de typos simples
                typo_type = random.choice(['swap', 'substitute', 'delete'])
                
                if typo_type == 'swap' and len(word) > 3:
                    # Échanger deux caractères adjacents
                    pos = random.randint(1, len(word) - 2)
                    chars = list(word)
                    chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
                    words[idx] = ''.join(chars)
                elif typo_type == 'substitute' and len(word) > 2:
                    # Substituer un caractère
                    pos = random.randint(1, len(word) - 1)
                    chars = list(word)
                    chars[pos] = random.choice('abcdefghijklmnopqrstuvwxyz')
                    words[idx] = ''.join(chars)
                elif typo_type == 'delete' and len(word) > 3:
                    # Supprimer un caractère
                    pos = random.randint(1, len(word) - 1)
                    words[idx] = word[:pos] + word[pos + 1:]
        
        return ' '.join(words)
    
    def _change_case_randomly(self, text: str, change_rate: float = 0.1) -> str:
        """Change la casse de certains caractères aléatoirement."""
        chars = list(text)
        n_changes = int(len(chars) * change_rate)
        
        # Choisir des positions aléatoires pour changer la casse
        change_indices = random.sample(
            [i for i, c in enumerate(chars) if c.isalpha()], 
            min(n_changes, sum(1 for c in chars if c.isalpha()))
        )
        
        for idx in change_indices:
            if chars[idx].islower():
                chars[idx] = chars[idx].upper()
            else:
                chars[idx] = chars[idx].lower()
        
        return ''.join(chars)
    
    def class_imbalance_stability_test(self, texts: List[str], imbalance_ratios: List[float] = None) -> Dict[str, Any]:
        """
        Test de stabilité face au déséquilibre des classes.
        
        Args:
            texts: Liste des textes à tester
            imbalance_ratios: Ratios de déséquilibre à tester
            
        Returns:
            Résultats de stabilité au déséquilibre
        """
        if imbalance_ratios is None:
            imbalance_ratios = [0.1, 0.3, 0.5, 0.7]
        
        self.logger.info(f"Test de stabilité au déséquilibre sur {len(texts)} textes")
        
        # D'abord, analyser tous les textes pour avoir la distribution de base
        base_predictions = []
        for text in texts:
            try:
                result = self.analyzer.analyze_sentiment(text)
                base_predictions.append(result['sentiment'])
            except Exception as e:
                self.logger.error(f"Erreur lors de l'analyse de base: {e}")
                continue
        
        if not base_predictions:
            return {'error': 'Aucune prédiction de base obtenue'}
        
        base_distribution = Counter(base_predictions)
        stability_results = {}
        
        for ratio in imbalance_ratios:
            self.logger.info(f"  Test avec ratio de déséquilibre: {ratio}")
            
            # Créer un échantillon déséquilibré
            imbalanced_texts = self._create_imbalanced_sample(texts, base_predictions, ratio)
            
            # Analyser l'échantillon déséquilibré
            imbalanced_predictions = []
            for text in imbalanced_texts:
                try:
                    result = self.analyzer.analyze_sentiment(text)
                    imbalanced_predictions.append(result['sentiment'])
                except Exception as e:
                    continue
            
            if imbalanced_predictions:
                imbalanced_distribution = Counter(imbalanced_predictions)
                
                # Calculer les métriques de stabilité
                stability_score = self._calculate_distribution_similarity(
                    base_distribution, imbalanced_distribution
                )
                
                stability_results[f"ratio_{ratio}"] = {
                    'stability_score': stability_score,
                    'base_distribution': dict(base_distribution),
                    'imbalanced_distribution': dict(imbalanced_distribution),
                    'sample_size': len(imbalanced_texts)
                }
        
        # Calcul de la stabilité globale
        stability_scores = [
            result['stability_score'] 
            for result in stability_results.values() 
            if isinstance(result, dict) and 'stability_score' in result
        ]
        
        overall_stability = np.mean(stability_scores) if stability_scores else 0.0
        stability_variance = np.var(stability_scores) if len(stability_scores) > 1 else 0.0
        worst_case_performance = min(stability_scores) if stability_scores else 0.0
        
        return {
            'overall_stability_score': overall_stability,
            'stability_variance': stability_variance,
            'worst_case_performance': worst_case_performance,
            'detailed_results': stability_results,
            'imbalance_ratios_tested': imbalance_ratios
        }
    
    def _create_imbalanced_sample(self, texts: List[str], predictions: List[str], minority_ratio: float) -> List[str]:
        """Crée un échantillon déséquilibré."""
        # Créer un DataFrame temporaire
        df = pd.DataFrame({'text': texts[:len(predictions)], 'sentiment': predictions})
        
        # Trouver les classes
        unique_classes = df['sentiment'].unique()
        if len(unique_classes) < 2:
            return texts[:min(50, len(texts))]  # Retourner un échantillon si pas assez de classes
        
        # Déterminer la classe majoritaire et minoritaires
        class_counts = df['sentiment'].value_counts()
        majority_class = class_counts.index[0]
        minority_classes = class_counts.index[1:]
        
        # Calculer les tailles d'échantillon
        total_sample_size = min(100, len(texts))  # Limiter pour la performance
        minority_size = int(total_sample_size * minority_ratio)
        majority_size = total_sample_size - minority_size
        
        # Échantillonner
        majority_sample = df[df['sentiment'] == majority_class].sample(
            n=min(majority_size, len(df[df['sentiment'] == majority_class])),
            random_state=42
        )
        
        minority_sample = pd.DataFrame()
        for minority_class in minority_classes:
            class_df = df[df['sentiment'] == minority_class]
            if len(class_df) > 0:
                sample_size = minority_size // len(minority_classes)
                class_sample = class_df.sample(
                    n=min(sample_size, len(class_df)),
                    random_state=42
                )
                minority_sample = pd.concat([minority_sample, class_sample])
        
        final_sample = pd.concat([majority_sample, minority_sample])
        return final_sample['text'].tolist()
    
    def _calculate_distribution_similarity(self, dist1: Counter, dist2: Counter) -> float:
        """Calcule la similarité entre deux distributions."""
        # Normaliser les distributions
        total1 = sum(dist1.values())
        total2 = sum(dist2.values())
        
        if total1 == 0 or total2 == 0:
            return 0.0
        
        norm_dist1 = {k: v / total1 for k, v in dist1.items()}
        norm_dist2 = {k: v / total2 for k, v in dist2.items()}
        
        # Calculer la distance de Jensen-Shannon (simplifiée)
        all_keys = set(norm_dist1.keys()) | set(norm_dist2.keys())
        
        similarity = 0.0
        for key in all_keys:
            p1 = norm_dist1.get(key, 0)
            p2 = norm_dist2.get(key, 0)
            # Similarité basée sur la différence absolue
            similarity += 1 - abs(p1 - p2)
        
        return similarity / len(all_keys) if all_keys else 0.0

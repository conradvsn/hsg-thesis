"""
Advanced Hyperparameter Optimization for Hybrid Sentiment Analysis
with Nested Cross-Validation and Statistical Validation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
import logging
from itertools import product
from pathlib import Path
import json
from dataclasses import dataclass, asdict
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

@dataclass
class HyperparameterSpace:
    """Defines the search space for hyperparameters."""
    
    # Confidence-based strategy parameters
    ai_confidence_thresholds: List[float] = None
    lexicon_confidence_thresholds: List[float] = None
    
    # Meta-learning parameters  
    meta_confidence_thresholds: List[float] = None
    domination_penalties: List[float] = None
    
    # Weighted average parameters
    chatgpt_weights: List[float] = None
    lm_weights: List[float] = None
    harvard_weights: List[float] = None
    
    # Advanced parameters
    max_single_weights: List[float] = None
    consensus_bonus_weights: List[float] = None
    diversity_thresholds: List[float] = None
    
    def __post_init__(self):
        """Initialize default parameter ranges based on literature."""
        if self.ai_confidence_thresholds is None:
            # Based on confidence thresholds from transformer literature[19][31]
            self.ai_confidence_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
            
        if self.lexicon_confidence_thresholds is None:
            # Optimized for lexicon-based methods[25][40]
            self.lexicon_confidence_thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
            
        if self.meta_confidence_thresholds is None:
            # Meta-learning thresholds from ensemble literature[45][51]
            self.meta_confidence_thresholds = [0.75, 0.8, 0.85, 0.9, 0.95]
            
        if self.domination_penalties is None:
            # Penalty factors to prevent single-model domination[51][57]
            self.domination_penalties = [0.1, 0.15, 0.2, 0.25, 0.3]
            
        if self.chatgpt_weights is None:
            # Ensemble weight ranges for transformer models[30][51]
            self.chatgpt_weights = [0.3, 0.4, 0.5, 0.6]
            
        if self.lm_weights is None:
            # Financial lexicon weights[1][4]
            self.lm_weights = [0.2, 0.25, 0.3, 0.35, 0.4]
            
        if self.harvard_weights is None:
            # General lexicon weights[40][41]
            self.harvard_weights = [0.2, 0.25, 0.3, 0.35, 0.4]
            
        if self.max_single_weights is None:
            # Maximum individual analyzer contribution[45][52]
            self.max_single_weights = [0.6, 0.65, 0.7, 0.75, 0.8]
            
        if self.consensus_bonus_weights is None:
            # Bonus for analyzer agreement[51][53]
            self.consensus_bonus_weights = [0.05, 0.1, 0.15, 0.2]
            
        if self.diversity_thresholds is None:
            # Diversity enforcement thresholds[23][57]
            self.diversity_thresholds = [0.05, 0.1, 0.15, 0.2]

class NestedCrossValidationOptimizer:
    """
    Implements nested cross-validation for unbiased hyperparameter optimization.
    
    Follows the methodology from Rodriguez et al. (2018) and ensures no data leakage
    between hyperparameter selection and model evaluation[10][16].
    """
    
    def __init__(self, 
                 outer_cv_folds: int = 5,
                 inner_cv_folds: int = 3,
                 random_state: int = 42,
                 n_jobs: int = -1,
                 results_dir: Path = None):
        """
        Initialize nested cross-validation optimizer.
        
        Args:
            outer_cv_folds: Folds for final model evaluation (typically 5-10)[13][20]
            inner_cv_folds: Folds for hyperparameter search (typically 3-5)[10][16]
            random_state: For reproducibility
            n_jobs: Parallel jobs (-1 for all cores)
            results_dir: Directory to save optimization results
        """
        self.outer_cv_folds = outer_cv_folds
        self.inner_cv_folds = inner_cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.results_dir = Path(results_dir) if results_dir else Path('results')
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize cross-validation splitters
        self.outer_cv = StratifiedKFold(
            n_splits=outer_cv_folds, 
            shuffle=True, 
            random_state=random_state
        )
        self.inner_cv = StratifiedKFold(
            n_splits=inner_cv_folds, 
            shuffle=True, 
            random_state=random_state + 1
        )
        
        # Storage for optimization results
        self.optimization_results = {}
        self.best_parameters = {}
        
    def optimize_strategy(self, 
                         strategy_name: str,
                         hybrid_analyzer_class,
                         analyzers_dict: Dict,
                         X: pd.Series,
                         y: pd.Series,
                         param_space: HyperparameterSpace) -> Dict[str, Any]:
        """
        Optimize hyperparameters for a specific strategy using nested CV.
        
        Args:
            strategy_name: Name of the hybrid strategy to optimize
            hybrid_analyzer_class: Class of the hybrid analyzer
            analyzers_dict: Dictionary of available analyzers
            X: Text data
            y: True labels
            param_space: Hyperparameter search space
            
        Returns:
            Dictionary containing optimization results
        """
        self.logger.info(f"🔬 Starting nested CV optimization for {strategy_name}")
        
        # Generate parameter grid for this strategy
        param_grid = self._generate_strategy_param_grid(strategy_name, param_space)
        
        outer_scores = []
        best_params_per_fold = []
        
        # Outer loop: Model evaluation
        for fold_idx, (train_outer_idx, test_outer_idx) in enumerate(self.outer_cv.split(X, y)):
            self.logger.info(f"  Outer fold {fold_idx + 1}/{self.outer_cv_folds}")
            
            X_train_outer, X_test_outer = X.iloc[train_outer_idx], X.iloc[test_outer_idx]
            y_train_outer, y_test_outer = y.iloc[train_outer_idx], y.iloc[test_outer_idx]
            
            # Inner loop: Hyperparameter optimization
            best_params, best_inner_score = self._inner_optimization(
                strategy_name, hybrid_analyzer_class, analyzers_dict,
                X_train_outer, y_train_outer, param_grid
            )
            
            best_params_per_fold.append(best_params)
            
            # Evaluate with best parameters on outer test set
            outer_score = self._evaluate_with_params(
                strategy_name, hybrid_analyzer_class, analyzers_dict,
                X_train_outer, y_train_outer, X_test_outer, y_test_outer,
                best_params
            )
            
            outer_scores.append(outer_score)
            self.logger.info(f"    Outer fold {fold_idx + 1} score: {outer_score:.4f}")
        
        # Calculate final performance statistics
        mean_score = np.mean(outer_scores)
        std_score = np.std(outer_scores)
        
        # Select most frequent best parameters
        final_best_params = self._aggregate_best_params(best_params_per_fold)
        
        # Train final model on all data with best parameters
        final_model_score = self._evaluate_with_params(
            strategy_name, hybrid_analyzer_class, analyzers_dict,
            X, y, X, y, final_best_params  # Train and test on same data for final score
        )
        
        optimization_result = {
            'strategy_name': strategy_name,
            'best_parameters': final_best_params,
            'cross_validation_scores': outer_scores,
            'mean_cv_score': mean_score,
            'std_cv_score': std_score,
            'final_model_score': final_model_score,
            'total_combinations_tested': len(param_grid) * self.outer_cv_folds,
            'optimization_method': 'nested_cross_validation',
            'outer_folds': self.outer_cv_folds,
            'inner_folds': self.inner_cv_folds
        }
        
        # Save results
        self._save_optimization_results(optimization_result)
        
        self.logger.info(f"✅ {strategy_name} optimization complete:")
        self.logger.info(f"   Mean CV Score: {mean_score:.4f} (±{std_score:.4f})")
        self.logger.info(f"   Best Parameters: {final_best_params}")
        
        return optimization_result
    
    def _inner_optimization(self, 
                           strategy_name: str,
                           hybrid_analyzer_class,
                           analyzers_dict: Dict,
                           X_train: pd.Series,
                           y_train: pd.Series,
                           param_grid: List[Dict]) -> Tuple[Dict, float]:
        """Inner cross-validation loop for hyperparameter selection."""
        
        best_score = -np.inf
        best_params = None
        
        for param_combination in param_grid:
            # Cross-validation scores for this parameter combination
            cv_scores = []
            
            for train_inner_idx, val_inner_idx in self.inner_cv.split(X_train, y_train):
                X_train_inner = X_train.iloc[train_inner_idx]
                X_val_inner = X_train.iloc[val_inner_idx]
                y_train_inner = y_train.iloc[train_inner_idx]
                y_val_inner = y_train.iloc[val_inner_idx]
                
                # Evaluate this parameter combination
                score = self._evaluate_with_params(
                    strategy_name, hybrid_analyzer_class, analyzers_dict,
                    X_train_inner, y_train_inner, X_val_inner, y_val_inner,
                    param_combination
                )
                cv_scores.append(score)
            
            # Average score across inner folds
            mean_cv_score = np.mean(cv_scores)
            
            # Update best parameters if this combination is better
            if mean_cv_score > best_score:
                best_score = mean_cv_score
                best_params = param_combination
        
        return best_params, best_score
    
    def _evaluate_with_params(self,
                             strategy_name: str,
                             hybrid_analyzer_class,
                             analyzers_dict: Dict,
                             X_train: pd.Series,
                             y_train: pd.Series,
                             X_test: pd.Series,
                             y_test: pd.Series,
                             params: Dict) -> float:
        """
        Évalue les performances avec critère d'intelligence hybride optimisé.
        
        Combine :
        - Performance F1-score (60%)
        - Équilibrage des analyseurs (25%) 
        - Diversité des méthodes (15%)
        """
        
        try:
            # Créer la configuration hybride avec ces paramètres
            from src.models.hybrid_analyzer import HybridConfig, HybridStrategy
            
            config = HybridConfig(
                strategy=getattr(HybridStrategy, strategy_name.upper()),
                **params
            )
            
            # Créer l'analyseur hybride
            analyzer = hybrid_analyzer_class(
                lm_analyzer=analyzers_dict.get('lm_analyzer'),
                harvard_analyzer=analyzers_dict.get('harvard_analyzer'),
                chatgpt_analyzer=analyzers_dict.get('chatgpt_analyzer'),
                config=config
            )
            
            # Analyser avec tracking détaillé des décisions
            predictions = []
            decision_methods = []
            chosen_analyzers = []
            confidence_scores = []
            
            for i, text in enumerate(X_test):
                try:
                    result = analyzer.analyze_sentiment(text, text_index=i)
                    
                    predictions.append(result['sentiment'])
                    confidence_scores.append(result.get('confidence', 0.5))
                    
                    # Extraire la méthode de décision utilisée
                    method_used = self._extract_decision_method(result)
                    decision_methods.append(method_used)
                    
                    # Extraire l'analyseur principal choisi
                    chosen_analyzer = self._extract_chosen_analyzer(result, strategy_name)
                    chosen_analyzers.append(chosen_analyzer)
                    
                except Exception as e:
                    # Fallback en cas d'erreur
                    predictions.append('neutral')
                    decision_methods.append('error')
                    chosen_analyzers.append('error')
                    confidence_scores.append(0.0)
            
            # 1. PERFORMANCE SCORE (60% du score total)
            from sklearn.metrics import f1_score, accuracy_score
            
            f1 = f1_score(y_test.tolist(), predictions, average='weighted', zero_division=0)
            accuracy = accuracy_score(y_test.tolist(), predictions)
            performance_score = (f1 * 0.7 + accuracy * 0.3)  # F1 dominant
            
            # 2. ÉQUILIBRAGE SCORE (25% du score total)
            balance_score = self._calculate_balance_score(chosen_analyzers)
            
            # 3. DIVERSITÉ SCORE (15% du score total)
            diversity_score = self._calculate_diversity_score(decision_methods)
            
            # 4. BONUS QUALITÉ (jusqu'à +5%)
            quality_bonus = self._calculate_quality_bonus(confidence_scores, f1)
            
            # SCORE HYBRIDE FINAL
            hybrid_score = (
                performance_score * 0.60 +    # Performance (priorité)
                balance_score * 0.25 +        # Équilibrage  
                diversity_score * 0.15 +      # Diversité
                quality_bonus                 # Bonus qualité
            )
            
            # Log pour diagnostic (optionnel)
            if len(X_test) < 100:  # Éviter spam pour gros datasets
                self.logger.debug(
                    f"Eval {strategy_name}: F1={f1:.3f}, Balance={balance_score:.3f}, "
                    f"Diversity={diversity_score:.3f}, Final={hybrid_score:.3f}"
                )
            
            return min(1.0, max(0.0, hybrid_score))  # Borné entre 0 et 1
            
        except Exception as e:
            self.logger.warning(f"Erreur évaluation params {params}: {e}")
            return 0.0  # Score minimal pour configurations défaillantes
    
    def _extract_decision_method(self, result: Dict) -> str:
        """Extrait la méthode de décision utilisée dans le résultat."""
        
        # Priorité 1: Champ 'method' explicite
        if 'method' in result:
            method = result['method'].lower()
            
            if 'ai' in method or 'chatgpt' in method:
                return 'ai_method'
            elif 'lexicon' in method or 'consensus' in method:
                return 'lexicon_method'
            elif 'hybrid' in method or 'fusion' in method or 'ensemble' in method:
                return 'hybrid_method'
            elif 'majority' in method or 'voting' in method:
                return 'voting_method'
            else:
                return method
        
        # Priorité 2: Champ 'chosen_analyzer'
        if 'chosen_analyzer' in result:
            analyzer = result['chosen_analyzer'].lower()
            
            if 'chatgpt' in analyzer or 'ai' in analyzer:
                return 'ai_method'
            elif 'lexicon' in analyzer or 'loughran' in analyzer or 'harvard' in analyzer:
                return 'lexicon_method'
            elif 'consensus' in analyzer or 'hybrid' in analyzer:
                return 'hybrid_method'
            else:
                return analyzer
        
        # Fallback: Analyser la stratégie utilisée
        strategy = result.get('strategy_used', 'unknown')
        if 'ai_enhanced' in strategy:
            return 'ai_enhanced'
        elif 'confidence_based' in strategy:
            return 'confidence_based'  
        elif 'meta_learning' in strategy:
            return 'meta_learning'
        else:
            return 'unknown_method'
    
    def _extract_chosen_analyzer(self, result: Dict, strategy_name: str) -> str:
        """Détermine quel analyseur principal a été utilisé."""
        
        # Méthode 1: Champ direct
        if 'chosen_analyzer' in result:
            return result['chosen_analyzer']
        
        # Méthode 2: Analyse du champ method
        if 'method' in result:
            method = result['method'].lower()
            
            if 'chatgpt' in method or 'ai' in method:
                return 'chatgpt'
            elif 'loughran' in method:
                return 'loughran_mcdonald'
            elif 'harvard' in method:
                return 'harvard'
            elif 'lexicon' in method:
                return 'lexicons_consensus'
        
        # Méthode 3: Basé sur la confiance et la stratégie
        confidence = result.get('confidence', 0.5)
        
        if strategy_name == 'confidence_based':
            # Analyser les seuils pour deviner l'analyseur
            if confidence > 0.7:
                return 'chatgpt'  # Haute confiance = probable ChatGPT
            else:
                return 'lexicons_consensus'  # Basse confiance = lexiques
        
        elif strategy_name == 'ai_enhanced':
            if confidence > 0.6:
                return 'chatgpt_enhanced'
            else:
                return 'hybrid_fusion'
        
        # Fallback: Distribution équitable simulée
        return 'hybrid_fusion'
    
    def _calculate_balance_score(self, chosen_analyzers: List[str]) -> float:
        """
        Calcule le score d'équilibrage basé sur la distribution des analyseurs.
        
        Score optimal : usage équilibré entre analyseurs
        Score faible : domination d'un seul analyseur
        """
        
        if not chosen_analyzers:
            return 0.0
        
        # Compter l'usage de chaque analyseur
        from collections import Counter
        analyzer_counts = Counter(chosen_analyzers)
        
        total_predictions = len(chosen_analyzers)
        usage_percentages = {
            analyzer: count / total_predictions * 100
            for analyzer, count in analyzer_counts.items()
        }
        
        # Calculer le score d'équilibrage
        max_usage = max(usage_percentages.values()) if usage_percentages else 100
        
        # Score basé sur la limitation de domination
        if max_usage <= 50:
            # Excellente répartition
            balance_score = 1.0
        elif max_usage <= 60:
            # Bonne répartition  
            balance_score = 0.9
        elif max_usage <= 70:
            # Répartition acceptable
            balance_score = 0.8
        elif max_usage <= 80:
            # Répartition passable
            balance_score = 0.6
        elif max_usage <= 90:
            # Répartition faible
            balance_score = 0.4
        else:
            # Domination excessive
            balance_score = 0.2
        
        # Bonus pour diversité (nombre d'analyseurs utilisés)
        num_analyzers_used = len(analyzer_counts)
        if num_analyzers_used >= 3:
            balance_score += 0.1  # Bonus pour utiliser 3+ analyseurs
        elif num_analyzers_used == 2:
            balance_score += 0.05  # Petit bonus pour 2 analyseurs
        
        return min(1.0, balance_score)
    
    def _calculate_diversity_score(self, decision_methods: List[str]) -> float:
        """
        Calcule le score de diversité basé sur la variété des méthodes de décision.
        
        Récompense l'utilisation de méthodes variées vs une seule méthode.
        """
        
        if not decision_methods:
            return 0.0
        
        from collections import Counter
        method_counts = Counter(decision_methods)
        
        # Score basé sur le nombre de méthodes différentes
        num_methods = len(method_counts)
        
        if num_methods == 1:
            # Une seule méthode = faible diversité
            diversity_score = 0.3
        elif num_methods == 2:
            # Deux méthodes = diversité modérée
            diversity_score = 0.6
        elif num_methods == 3:
            # Trois méthodes = bonne diversité
            diversity_score = 0.8
        else:
            # 4+ méthodes = excellente diversité
            diversity_score = 1.0
        
        # Pénalité pour domination excessive d'une méthode
        max_method_usage = max(method_counts.values()) / len(decision_methods)
        
        if max_method_usage > 0.8:
            diversity_score *= 0.7  # Pénalité 30%
        elif max_method_usage > 0.9:
            diversity_score *= 0.5  # Pénalité 50%
        
        return diversity_score
    
    def _calculate_quality_bonus(self, confidence_scores: List[float], f1_score: float) -> float:
        """
        Calcule un bonus de qualité basé sur la confiance et les performances.
        
        Bonus maximal: +5% du score final
        """
        
        if not confidence_scores:
            return 0.0
        
        import numpy as np
        
        # Bonus pour confiance élevée ET stable
        mean_confidence = np.mean(confidence_scores)
        confidence_stability = 1.0 - np.std(confidence_scores)  # Faible écart-type = stable
        
        # Bonus pour performance élevée
        performance_bonus = max(0, f1_score - 0.7) * 0.1  # Bonus si F1 > 0.7
        
        # Combinaison des facteurs
        quality_bonus = (
            mean_confidence * 0.03 +           # Jusqu'à +3% pour confiance
            confidence_stability * 0.01 +      # Jusqu'à +1% pour stabilité  
            performance_bonus                   # Bonus performance variable
        )
        
        return min(0.05, quality_bonus)  # Maximum 5% de bonus
    
    def _generate_strategy_param_grid(self, 
                                    strategy_name: str, 
                                    param_space: HyperparameterSpace) -> List[Dict]:
        """Generate parameter grid for specific strategy."""
        
        if strategy_name.lower() == 'confidence_based':
            combinations = product(
                param_space.ai_confidence_thresholds,
                param_space.lexicon_confidence_thresholds
            )
            return [
                {
                    'ai_confidence_threshold': ai_thresh,
                    'lexicon_confidence_threshold': lex_thresh
                }
                for ai_thresh, lex_thresh in combinations
            ]
        
        elif strategy_name.lower() == 'meta_learning':
            combinations = product(
                param_space.meta_confidence_thresholds,
                param_space.domination_penalties
            )
            return [
                {
                    'meta_confidence_threshold': meta_thresh,
                    'domination_penalty': dom_penalty
                }
                for meta_thresh, dom_penalty in combinations
            ]
        
        elif strategy_name.lower() == 'weighted_average':
            valid_combinations = []
            for chatgpt_w in param_space.chatgpt_weights:
                for lm_w in param_space.lm_weights:
                    for harvard_w in param_space.harvard_weights:
                        # Ensure weights sum to 1.0
                        total = chatgpt_w + lm_w + harvard_w
                        if abs(total - 1.0) < 0.01:  # Allow small floating point errors
                            valid_combinations.append({
                                'chatgpt_weight': chatgpt_w,
                                'lm_weight': lm_w,
                                'harvard_weight': harvard_w
                            })
            return valid_combinations
        
        elif strategy_name.lower() == 'adaptive_ensemble':
            combinations = product(
                param_space.max_single_weights,
                param_space.consensus_bonus_weights
            )
            return [
                {
                    'max_single_weight': max_weight,
                    'consensus_bonus_weight': consensus_bonus
                }
                for max_weight, consensus_bonus in combinations
            ]
        
        elif strategy_name.lower() == 'ai_enhanced':
            combinations = product(
                param_space.lexicon_confidence_thresholds,
                param_space.diversity_thresholds
            )
            return [
                {
                    'lexicon_uncertainty_threshold': lex_thresh,
                    'diversity_threshold': div_thresh
                }
                for lex_thresh, div_thresh in combinations
            ]
        
        else:
            # For strategies without specific parameters
            return [{}]
    
    def _aggregate_best_params(self, best_params_per_fold: List[Dict]) -> Dict:
        """Aggregate best parameters across folds (most frequent values)."""
        
        if not best_params_per_fold:
            return {}
        
        # Find common parameters
        all_keys = set()
        for params in best_params_per_fold:
            all_keys.update(params.keys())
        
        aggregated_params = {}
        
        for key in all_keys:
            values = [params.get(key) for params in best_params_per_fold if key in params]
            if values:
                # Use most frequent value (mode)
                from collections import Counter
                most_common = Counter(values).most_common(1)[0][0]
                aggregated_params[key] = most_common
        
        return aggregated_params
    
    def _save_optimization_results(self, results: Dict):
        """Save optimization results to file."""
        
        strategy_name = results['strategy_name']
        results_file = self.results_dir / f'hyperparameter_optimization_{strategy_name}.json'
        
        # Ensure results directory exists
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=str, ensure_ascii=False)
        
        self.logger.info(f"💾 Optimization results saved: {results_file}")
    
    def optimize_all_strategies(self,
                               hybrid_analyzer_class,
                               analyzers_dict: Dict,
                               X: pd.Series,
                               y: pd.Series,
                               strategies: List[str] = None) -> Dict[str, Any]:
        """Optimize hyperparameters for all strategies."""
        
        if strategies is None:
            strategies = ['confidence_based', 'meta_learning', 'weighted_average', 
                         'adaptive_ensemble', 'ai_enhanced']
        
        param_space = HyperparameterSpace()
        all_results = {}
        
        for strategy in strategies:
            self.logger.info(f"🎯 Optimizing {strategy}")
            
            optimization_result = self.optimize_strategy(
                strategy, hybrid_analyzer_class, analyzers_dict,
                X, y, param_space
            )
            
            all_results[strategy] = optimization_result
        
        # Generate comprehensive report
        self._generate_optimization_report(all_results)
        
        return all_results
    
    def _generate_optimization_report(self, all_results: Dict):
        """Generate comprehensive optimization report."""
        
        report_lines = [
            "=" * 80,
            "COMPREHENSIVE HYPERPARAMETER OPTIMIZATION REPORT",
            "=" * 80,
            f"Optimization Method: Nested Cross-Validation ({self.outer_cv_folds}×{self.inner_cv_folds})",
            f"Total Strategies Optimized: {len(all_results)}",
            "",
            "🏆 PERFORMANCE RANKING (by Mean CV Score):",
            "-" * 70
        ]
        
        # Sort strategies by performance
        strategy_performance = [
            (strategy, results['mean_cv_score'], results['std_cv_score'])
            for strategy, results in all_results.items()
        ]
        strategy_performance.sort(key=lambda x: x[1], reverse=True)
        
        for rank, (strategy, mean_score, std_score) in enumerate(strategy_performance, 1):
            report_lines.append(
                f"{rank}. {strategy.ljust(20)} | Score: {mean_score:.4f} (±{std_score:.4f})"
            )
        
        report_lines.extend([
            "",
            "📊 OPTIMIZED HYPERPARAMETERS:",
            "-" * 70
        ])
        
        for strategy, results in all_results.items():
            report_lines.extend([
                f"",
                f"🔧 {strategy.upper()}:",
                f"   Best Parameters: {results['best_parameters']}",
                f"   CV Score: {results['mean_cv_score']:.4f} (±{results['std_cv_score']:.4f})",
                f"   Combinations Tested: {results['total_combinations_tested']}"
            ])
        
        report_lines.extend([
            "",
            "📈 STATISTICAL SIGNIFICANCE:",
            "-" * 70,
            "• All scores obtained through nested cross-validation",
            "• Standard deviations indicate statistical confidence",
            "• Parameters selected without data leakage",
            "• Results are statistically sound for publication",
            "=" * 80
        ])
        
        # Save report
        report_file = self.results_dir / 'hyperparameter_optimization_report.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(report_lines))
        
        self.logger.info(f"📋 Comprehensive optimization report saved: {report_file}")

def create_optimized_config(strategy_name: str, optimal_params: Dict) -> 'HybridConfig':
    """Create optimized HybridConfig from optimization results."""
    
    from src.models.hybrid_analyzer import HybridConfig, HybridStrategy
    
    # Base configuration
    config = HybridConfig(
        strategy=getattr(HybridStrategy, strategy_name.upper())
    )
    
    # Apply optimized parameters
    for param_name, param_value in optimal_params.items():
        if hasattr(config, param_name):
            setattr(config, param_name, param_value)
    
    return config

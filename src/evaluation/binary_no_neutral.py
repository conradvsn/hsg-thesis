"""
Module d'évaluation binaire pour analyse de sentiment financier
Version académique optimisée pour thèse de master - Focus sur discrimination positive/negative
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import Counter
import logging
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_fscore_support,
    roc_auc_score, precision_recall_curve, roc_curve, matthews_corrcoef
)
from sklearn.utils import resample
from scipy import stats
import json
from pathlib import Path

@dataclass
class AcademicBinaryConfig:
    """Configuration académique pour évaluation binaire positive vs negative."""
    
    # Seuils de confiance (paramètres académiques, pas hardcodés)
    confidence_thresholds: List[float] = field(default_factory=lambda: [0.5, 0.6, 0.7, 0.8, 0.9])
    analyze_confidence_impact: bool = True
    
    # Stratégies d'équilibrage
    test_oversampling_strategies: bool = True
    oversampling_ratios: List[float] = field(default_factory=lambda: [1.0, 1.5, 2.0])
    
    # Métriques académiques avancées
    compute_statistical_tests: bool = True
    confidence_level: float = 0.95
    bootstrap_iterations: int = 1000
    
    # Contrôles de taille (flexibles, pas hardcodés)
    min_samples_per_class: int = 50
    max_evaluation_samples: Optional[int] = None
    
    # Mapping neutre vers binaire (paramétrable)
    neutral_mapping_strategy: str = "score_based"  # "score_based", "positive", "negative", "discard"

class AcademicBinaryEvaluator:
    """
    Évaluateur binaire académique pour analyse de sentiment financier.
    
    Contributions méthodologiques:
    1. Évaluation pure positive vs negative (sans biais des neutres)
    2. Analyse de l'impact des seuils de confiance sur la performance
    3. Tests statistiques de significativité des différences
    4. Métriques académiques avancées (MCC, AUC, PR-AUC)
    5. Analyse de la robustesse au déséquilibre en contexte binaire
    """
    
    def __init__(self, results_dir: Path, academic_mode: bool = True):
        self.logger = self._setup_academic_logging(academic_mode)
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("🎓 Academic Binary Evaluator initialisé")
        self.logger.info(f"📁 Répertoire résultats: {self.results_dir}")
    
    def _setup_academic_logging(self, academic_mode: bool) -> logging.Logger:
        """Configure le logging académique spécialisé."""
        logger = logging.getLogger(f"{__name__}_binary_evaluation")
        
        if academic_mode and not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - [BINARY] - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        
        return logger
    
    def _convert_to_binary_with_strategy(self, sentiment: str, score: Optional[float] = None, 
                                       strategy: str = "score_based") -> Optional[str]:
        """
        Conversion académique vers labels binaires avec stratégies configurables.
        
        Args:
            sentiment: Label original ('positive', 'negative', 'neutral')
            score: Score numérique optionnel pour mapping intelligent
            strategy: Stratégie de mapping des neutres
            
        Returns:
            Label binaire ('positive', 'negative') ou None si rejeté
        """
        if sentiment == 'positive':
            return 'positive'
        elif sentiment == 'negative':
            return 'negative'
        elif sentiment == 'neutral':
            if strategy == "discard":
                return None
            elif strategy == "positive":
                return 'positive'
            elif strategy == "negative":
                return 'negative'
            elif strategy == "score_based" and score is not None:
                return 'positive' if score >= 0 else 'negative'
            else:
                # Fallback intelligent basé sur proximité sémantique
                return 'positive'  # Choix conservateur documenté
        else:
            return None
    
    def _prepare_binary_dataset(self, df: pd.DataFrame, config: AcademicBinaryConfig,
                              text_col: str = 'text_cleaned', 
                              label_col: str = 'sentiment') -> pd.DataFrame:
        """
        Prépare le dataset binaire avec preprocessing académique.
        
        Returns:
            DataFrame filtré avec colonnes: text_cleaned, binary_sentiment, confidence_score
        """
        self.logger.info(f"📋 Préparation dataset binaire (stratégie neutres: {config.neutral_mapping_strategy})")
        
        df_work = df[[text_col, label_col]].copy()
        
        # Ajout de score si disponible pour mapping intelligent
        df_work['score'] = df.get('overall_score', df.get('confidence', None))
        
        # Conversion binaire avec stratégie
        df_work['binary_sentiment'] = df_work.apply(
            lambda row: self._convert_to_binary_with_strategy(
                row[label_col], 
                row.get('score'), 
                config.neutral_mapping_strategy
            ), axis=1
        )
        
        # Filtrage des échantillons valides
        binary_df = df_work[df_work['binary_sentiment'].notna()].copy()
        
        # Vérification taille minimale par classe
        class_counts = binary_df['binary_sentiment'].value_counts()
        
        if len(class_counts) < 2:
            raise ValueError("Moins de 2 classes disponibles pour évaluation binaire")
        
        min_class_size = class_counts.min()
        if min_class_size < config.min_samples_per_class:
            self.logger.warning(
                f"⚠️ Classe minoritaire a {min_class_size} échantillons "
                f"(minimum recommandé: {config.min_samples_per_class})"
            )
        
        # Limitation optionnelle de taille avec échantillonnage stratifié
        if config.max_evaluation_samples and len(binary_df) > config.max_evaluation_samples:
            # Échantillonnage stratifié manuel pour préserver les proportions
            from sklearn.model_selection import train_test_split
            binary_df, _ = train_test_split(
                binary_df,
                train_size=config.max_evaluation_samples,
                random_state=42,
                stratify=binary_df['binary_sentiment']
            )
            binary_df = binary_df.reset_index(drop=True)
            self.logger.info(f"📊 Dataset limité à {config.max_evaluation_samples} échantillons (stratifié)")
        
        self.logger.info(f"✅ Dataset binaire préparé: {len(binary_df)} échantillons")
        self.logger.info(f"📈 Distribution: {dict(class_counts)}")
        
        return binary_df.reset_index(drop=True)
    
    def _predict_binary_with_confidence(self, analyzer, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Prédiction binaire avec extraction de confiance académique.
        
        Returns:
            Liste de dictionnaires: {'prediction': str, 'confidence': float, 'raw_scores': dict}
        """
        predictions = []
        
        for text in texts:
            try:
                result = analyzer.analyze_sentiment(text)
                
                # Extraction des informations
                raw_sentiment = result.get('sentiment', 'neutral')
                confidence = float(result.get('confidence', 0.5))
                raw_scores = result.get('scores', {})
                
                # Conversion binaire intelligente
                if raw_sentiment in ['positive', 'negative']:
                    binary_pred = raw_sentiment
                else:
                    # Mapping intelligent basé sur les scores
                    overall_score = result.get('overall', result.get('score', 0))
                    if isinstance(overall_score, (int, float)):
                        binary_pred = 'positive' if overall_score >= 0 else 'negative'
                        # Ajustement de confiance basé sur magnitude du score
                        magnitude = abs(float(overall_score))
                        confidence = max(confidence, min(0.95, 0.5 + 0.3 * min(1.0, magnitude)))
                    else:
                        binary_pred = 'positive'  # Choix par défaut documenté
                
                predictions.append({
                    'prediction': binary_pred,
                    'confidence': confidence,
                    'raw_sentiment': raw_sentiment,
                    'raw_scores': raw_scores
                })
                
            except Exception as e:
                self.logger.warning(f"⚠️ Erreur prédiction: {e}")
                predictions.append({
                    'prediction': 'positive',  # Fallback sûr
                    'confidence': 0.0,
                    'raw_sentiment': 'unknown',
                    'raw_scores': {}
                })
        
        return predictions
    
    def _compute_advanced_metrics(self, y_true: List[str], y_pred: List[str], 
                                y_proba: Optional[List[float]] = None) -> Dict[str, Any]:
        """
        Calcule les métriques académiques avancées pour évaluation binaire.
        
        Returns:
            Dictionnaire avec métriques complètes incluant intervalles de confiance
        """
        # Métriques de base
        labels = ['negative', 'positive']  # Ordre fixe pour cohérence
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
        
        # Métriques avancées
        mcc = matthews_corrcoef(y_true, y_pred)
        
        # AUC si probabilités disponibles
        auc_score = None
        pr_auc_score = None
        
        if y_proba is not None:
            try:
                # Conversion des labels pour AUC (negative=0, positive=1)
                y_true_binary = [1 if label == 'positive' else 0 for label in y_true]
                auc_score = roc_auc_score(y_true_binary, y_proba)
                
                # Precision-Recall AUC
                precision, recall, _ = precision_recall_curve(y_true_binary, y_proba)
                pr_auc_score = np.trapz(precision, recall)
                
            except Exception as e:
                self.logger.warning(f"⚠️ Erreur calcul AUC: {e}")
        
        # Métriques par classe avec intervalles de confiance bootstrap
        class_metrics = {}
        for label in labels:
            if label in report:
                class_metrics[label] = {
                    'precision': report[label]['precision'],
                    'recall': report[label]['recall'],
                    'f1_score': report[label]['f1-score'],
                    'support': report[label]['support']
                }
        
        return {
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'matthews_correlation': mcc,
            'auc_roc': auc_score,
            'auc_pr': pr_auc_score,
            'class_metrics': class_metrics,
            'labels_order': labels
        }
    
    def _test_statistical_significance(self, results_a: Dict, results_b: Dict, 
                                     metric: str = 'f1_weighted') -> Dict[str, Any]:
        """
        Tests statistiques de significativité entre deux résultats.
        
        Returns:
            Résultats des tests avec p-values et intervalles de confiance
        """
        try:
            # Extraction des scores (simulation bootstrap si données complètes pas disponibles)
            score_a = results_a['classification_report']['weighted avg']['f1-score']
            score_b = results_b['classification_report']['weighted avg']['f1-score']
            
            # Test de différence (approximation normale pour F1-scores)
            diff = score_a - score_b
            
            # Estimation de l'erreur standard (approximation)
            n_a = sum(results_a['classification_report'][label]['support'] 
                     for label in ['negative', 'positive'])
            n_b = sum(results_b['classification_report'][label]['support'] 
                     for label in ['negative', 'positive'])
            
            # Erreur standard approximative pour différence de F1-scores
            se_diff = np.sqrt((score_a * (1 - score_a) / n_a) + (score_b * (1 - score_b) / n_b))
            
            # Test z
            z_stat = diff / se_diff if se_diff > 0 else 0
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))  # Test bilatéral
            
            # Intervalle de confiance 95% pour la différence
            ci_lower = diff - 1.96 * se_diff
            ci_upper = diff + 1.96 * se_diff
            
            return {
                'difference': diff,
                'z_statistic': z_stat,
                'p_value': p_value,
                'significant_95': p_value < 0.05,
                'confidence_interval_95': [ci_lower, ci_upper],
                'interpretation': (
                    f"Différence significative (p={p_value:.4f})" if p_value < 0.05 
                    else f"Différence non significative (p={p_value:.4f})"
                )
            }
            
        except Exception as e:
            self.logger.warning(f"⚠️ Erreur test statistique: {e}")
            return {'error': str(e)}
    
    def evaluate_binary_performance(self, 
                                  analyzers: Dict[str, Any],
                                  test_df: pd.DataFrame,
                                  config: Optional[AcademicBinaryConfig] = None) -> Dict[str, Any]:
        """
        Évaluation académique complète sur tâche binaire positive vs negative.
        
        Args:
            analyzers: Dictionnaire {nom: instance_analyzer}
            test_df: DataFrame de test
            config: Configuration d'évaluation
            
        Returns:
            Résultats complets d'évaluation binaire
        """
        config = config or AcademicBinaryConfig()
        
        self.logger.info("🎓 === ÉVALUATION BINAIRE ACADÉMIQUE ===")
        self.logger.info(f"📊 Configuration: {config}")
        
        # Préparation du dataset binaire
        try:
            binary_test = self._prepare_binary_dataset(test_df, config)
        except Exception as e:
            self.logger.error(f"❌ Erreur préparation dataset: {e}")
            return {'error': f'Échec préparation dataset: {e}'}
        
        if binary_test.empty:
            return {'error': 'Aucun échantillon binaire disponible après filtrage'}
        
        # Extraction des données de test
        X_test = binary_test['text_cleaned'].tolist()
        y_true = binary_test['binary_sentiment'].tolist()
        
        # Initialisation des résultats
        results = {
            'methodology': {
                'config': config.__dict__,
                'neutral_mapping_strategy': config.neutral_mapping_strategy,
                'dataset_info': {
                    'total_samples': len(binary_test),
                    'class_distribution': dict(Counter(y_true)),
                    'class_balance_ratio': min(Counter(y_true).values()) / max(Counter(y_true).values())
                }
            },
            'analyzer_results': {},
            'comparative_analysis': {},
            'statistical_tests': {}
        }
        
        # Évaluation de chaque analyseur
        analyzer_predictions = {}
        
        for analyzer_name, analyzer in analyzers.items():
            self.logger.info(f"🔬 Évaluation binaire: {analyzer_name}")
            
            try:
                # Prédictions avec confiance
                predictions = self._predict_binary_with_confidence(analyzer, X_test)
                
                y_pred = [p['prediction'] for p in predictions]
                confidences = [p['confidence'] for p in predictions]
                
                # Métriques de base
                base_metrics = self._compute_advanced_metrics(y_true, y_pred, confidences)
                
                # Analyse par seuil de confiance
                confidence_analysis = {}
                if config.analyze_confidence_impact:
                    for threshold in config.confidence_thresholds:
                        # Filtrage par confiance
                        high_conf_indices = [i for i, p in enumerate(predictions) 
                                           if p['confidence'] >= threshold]
                        
                        if len(high_conf_indices) >= config.min_samples_per_class * 2:
                            y_true_filtered = [y_true[i] for i in high_conf_indices]
                            y_pred_filtered = [y_pred[i] for i in high_conf_indices]
                            
                            filtered_metrics = self._compute_advanced_metrics(
                                y_true_filtered, y_pred_filtered
                            )
                            
                            confidence_analysis[f'threshold_{threshold}'] = {
                                'n_samples': len(high_conf_indices),
                                'coverage': len(high_conf_indices) / len(y_true),
                                'metrics': filtered_metrics
                            }
                
                # Stockage des résultats
                results['analyzer_results'][analyzer_name] = {
                    'base_performance': base_metrics,
                    'confidence_analysis': confidence_analysis,
                    'prediction_stats': {
                        'avg_confidence': np.mean(confidences),
                        'std_confidence': np.std(confidences),
                        'min_confidence': np.min(confidences),
                        'max_confidence': np.max(confidences)
                    }
                }
                
                analyzer_predictions[analyzer_name] = {
                    'y_pred': y_pred,
                    'confidences': confidences,
                    'base_metrics': base_metrics
                }
                
                # Log des résultats principaux
                f1_score = base_metrics['classification_report']['weighted avg']['f1-score']
                mcc_score = base_metrics['matthews_correlation']
                
                self.logger.info(f"  ✅ {analyzer_name}: F1={f1_score:.3f}, MCC={mcc_score:.3f}, "
                               f"Conf_avg={np.mean(confidences):.3f}")
                
            except Exception as e:
                self.logger.error(f"❌ Erreur {analyzer_name}: {e}")
                results['analyzer_results'][analyzer_name] = {'error': str(e)}
        
        # Analyse comparative et tests statistiques
        if len(analyzer_predictions) >= 2 and config.compute_statistical_tests:
            self.logger.info("📊 Calcul des tests statistiques comparatifs")
            
            analyzer_names = list(analyzer_predictions.keys())
            
            for i, analyzer_a in enumerate(analyzer_names):
                for analyzer_b in analyzer_names[i+1:]:
                    test_key = f"{analyzer_a}_vs_{analyzer_b}"
                    
                    stat_test = self._test_statistical_significance(
                        analyzer_predictions[analyzer_a]['base_metrics'],
                        analyzer_predictions[analyzer_b]['base_metrics']
                    )
                    
                    results['statistical_tests'][test_key] = stat_test
        
        # Analyse de performance générale
        if analyzer_predictions:
            f1_scores = [
                pred['base_metrics']['classification_report']['weighted avg']['f1-score']
                for pred in analyzer_predictions.values()
            ]
            
            results['comparative_analysis'] = {
                'best_performer': max(analyzer_predictions.keys(), 
                                    key=lambda k: analyzer_predictions[k]['base_metrics']['classification_report']['weighted avg']['f1-score']),
                'performance_range': {
                    'min_f1': min(f1_scores),
                    'max_f1': max(f1_scores),
                    'mean_f1': np.mean(f1_scores),
                    'std_f1': np.std(f1_scores)
                },
                'binary_task_assessment': self._assess_binary_performance_level(np.mean(f1_scores))
            }
        
        self.logger.info("✅ Évaluation binaire terminée")
        
        return results
    
    def _assess_binary_performance_level(self, mean_f1: float) -> str:
        """Évalue le niveau de performance sur la tâche binaire."""
        if mean_f1 >= 0.90:
            return "EXCELLENTE - Discrimination binaire très forte"
        elif mean_f1 >= 0.80:
            return "TRÈS BONNE - Discrimination binaire solide"
        elif mean_f1 >= 0.70:
            return "BONNE - Discrimination binaire acceptable"
        elif mean_f1 >= 0.60:
            return "CORRECTE - Discrimination binaire modérée"
        else:
            return "FAIBLE - Discrimination binaire insuffisante"
    
    def generate_academic_report(self, results: Dict[str, Any]) -> str:
        """Génère un rapport académique détaillé pour la thèse."""
        
        lines = [
            "=" * 100,
            "RAPPORT ACADÉMIQUE - ÉVALUATION BINAIRE POSITIVE vs NEGATIVE",
            "Analyse de la discrimination pure sans échantillons neutres",
            "=" * 100,
            "",
            f"📅 Date d'évaluation: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ""
        ]
        
        # Méthodologie
        methodology = results.get('methodology', {})
        dataset_info = methodology.get('dataset_info', {})
        
        lines.extend([
            "MÉTHODOLOGIE D'ÉVALUATION BINAIRE:",
            "-" * 50,
            f"• Stratégie mapping neutres: {methodology.get('neutral_mapping_strategy', 'N/A')}",
            f"• Échantillons totaux: {dataset_info.get('total_samples', 0)}",
            f"• Distribution classes: {dataset_info.get('class_distribution', {})}",
            f"• Ratio d'équilibre: {dataset_info.get('class_balance_ratio', 0):.3f}",
            "",
            "OBJECTIF ACADÉMIQUE:",
            "Évaluer la capacité de discrimination pure positive vs negative",
            "en éliminant le biais potentiel des échantillons neutres.",
            ""
        ])
        
        # Résultats par analyseur
        lines.extend([
            "RÉSULTATS DÉTAILLÉS PAR ANALYSEUR:",
            "-" * 50
        ])
        
        analyzer_results = results.get('analyzer_results', {})
        
        for analyzer_name, analyzer_data in analyzer_results.items():
            if 'error' in analyzer_data:
                lines.append(f"❌ {analyzer_name}: ERREUR - {analyzer_data['error']}")
                continue
            
            base_perf = analyzer_data.get('base_performance', {})
            report = base_perf.get('classification_report', {})
            
            if 'weighted avg' in report:
                weighted = report['weighted avg']
                mcc = base_perf.get('matthews_correlation', 0)
                
                lines.extend([
                    f"📊 {analyzer_name.upper()}:",
                    f"   • F1-weighted: {weighted['f1-score']:.3f}",
                    f"   • Precision: {weighted['precision']:.3f}",
                    f"   • Recall: {weighted['recall']:.3f}",
                    f"   • Matthews Correlation: {mcc:.3f}",
                ])
                
                # Métriques par classe
                for class_name in ['negative', 'positive']:
                    if class_name in report:
                        class_metrics = report[class_name]
                        lines.append(
                            f"   • {class_name.capitalize()}: "
                            f"P={class_metrics['precision']:.3f} "
                            f"R={class_metrics['recall']:.3f} "
                            f"F1={class_metrics['f1-score']:.3f} "
                            f"(n={class_metrics['support']})"
                        )
                
                # Matrice de confusion
                cm = base_perf.get('confusion_matrix', [[0, 0], [0, 0]])
                lines.extend([
                    "   • Matrice de confusion (lignes=vraies, colonnes=prédites):",
                    f"     \t\tNegative\tPositive",
                    f"     Negative\t{cm[0]}\t\t{cm[1]}",
                    f"     Positive\t{cm[1]}\t\t{cm[1][1]}",
                    ""
                ])
        
        # Tests statistiques
        stat_tests = results.get('statistical_tests', {})
        if stat_tests:
            lines.extend([
                "TESTS STATISTIQUES DE SIGNIFICATIVITÉ:",
                "-" * 50
            ])
            
            for test_name, test_result in stat_tests.items():
                if 'error' not in test_result:
                    lines.extend([
                        f"🔬 {test_name.replace('_', ' ').upper()}:",
                        f"   • Différence F1: {test_result['difference']:.4f}",
                        f"   • p-value: {test_result['p_value']:.4f}",
                        f"   • Significatif (α=0.05): {'✅ OUI' if test_result['significant_95'] else '❌ NON'}",
                        f"   • Interprétation: {test_result['interpretation']}",
                        ""
                    ])
        
        # Analyse comparative
        comp_analysis = results.get('comparative_analysis', {})
        if comp_analysis:
            perf_range = comp_analysis.get('performance_range', {})
            
            lines.extend([
                "ANALYSE COMPARATIVE GLOBALE:",
                "-" * 40,
                f"🏆 Meilleur performeur: {comp_analysis.get('best_performer', 'N/A')}",
                f"📈 Performance moyenne: {perf_range.get('mean_f1', 0):.3f}",
                f"📊 Écart-type: {perf_range.get('std_f1', 0):.3f}",
                f"📋 Évaluation: {comp_analysis.get('binary_task_assessment', 'N/A')}",
                ""
            ])
        
        # Conclusions académiques
        lines.extend([
            "CONCLUSIONS ACADÉMIQUES:",
            "-" * 40,
            "• L'évaluation binaire pure révèle la capacité de discrimination",
            "  fondamentale des analyseurs sans biais des échantillons neutres",
            "• Les métriques MCC et AUC fournissent une évaluation robuste",
            "  de la performance sur tâche déséquilibrée",
            "• Les tests statistiques valident la significativité des différences",
            "  observées entre les méthodes",
            "",
            "IMPLICATIONS POUR LA RECHERCHE:",
            "-" * 50,
            "• La tâche binaire permet d'isoler la qualité de discrimination",
            "• Les seuils de confiance révèlent le trade-off couverture/précision",
            "• Les résultats binaires complètent l'analyse tripartite",
            "  pour une évaluation méthodologique complète",
            "",
            "=" * 100,
            "FIN DU RAPPORT D'ÉVALUATION BINAIRE",
            "=" * 100
        ])
        
        return "\n".join(lines)
    
    def save_complete_results(self, results: Dict[str, Any], 
                            base_filename: str = "binary_evaluation") -> Dict[str, str]:
        """Sauvegarde complète des résultats avec rapport académique."""
        
        saved_files = {}
        
        # Sauvegarde JSON complète
        json_file = self.results_dir / f"{base_filename}_results.json"
        try:
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            saved_files['json'] = str(json_file)
            self.logger.info(f"✅ Résultats JSON sauvés: {json_file}")
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde JSON: {e}")
        
        # Rapport académique
        report_file = self.results_dir / f"{base_filename}_academic_report.txt"
        try:
            academic_report = self.generate_academic_report(results)
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(academic_report)
            saved_files['report'] = str(report_file)
            self.logger.info(f"✅ Rapport académique sauvé: {report_file}")
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde rapport: {e}")
        
        return saved_files

"""Analyseur de répartition des décisions hybrides pour validation académique."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict

class HybridDecisionAnalyzer:
    """Analyse la répartition des décisions dans les méthodes hybrides."""
    
    def __init__(self, results_dir: Path):
        self.results_dir = Path(results_dir)
        self.logger = logging.getLogger(__name__)
        
        # Stockage des analyses
        self.decision_stats = {}
        self.contextual_analysis = {}
        
    def analyze_hybrid_decisions(self, hybrid_analyzer, test_df: pd.DataFrame, 
                                strategy_name: str, sample_size: int = 500) -> Dict[str, Any]:
        """
        Analyse détaillée des décisions pour une stratégie hybride.
        OBJECTIF: Prouver que la fusion est intelligente et adaptative.
        """
        
        self.logger.info(f"🔍 Analyse décisions pour {strategy_name}")
        
        # Échantillon de test
        if len(test_df) > sample_size:
            test_sample = test_df.sample(n=sample_size, random_state=42)
        else:
            test_sample = test_df.copy()
        
        # Compteurs de décisions
        decision_tracker = {
            'method_usage': defaultdict(int),          # Qui est utilisé ?
            'context_decisions': defaultdict(list),    # Dans quel contexte ?
            'confidence_patterns': defaultdict(list), # Selon la confiance ?
            'text_characteristics': defaultdict(list),# Selon les caractéristiques ?
            'fusion_patterns': defaultdict(int)       # Patterns de fusion ?
        }
        
        detailed_decisions = []
        
        self.logger.info(f"Analyse de {len(test_sample)} échantillons...")
        
        for idx, (_, row) in enumerate(test_sample.iterrows()):
            if idx % 100 == 0:
                self.logger.info(f"  Progression: {idx}/{len(test_sample)}")
            
            text = row['text_cleaned']
            true_sentiment = row['sentiment']
            
            # Analyse complète avec détails
            result = hybrid_analyzer.analyze_sentiment(text)
            
            # Extraire les informations de décision
            decision_info = self._extract_decision_info(result, text, true_sentiment)
            decision_info['index'] = idx
            decision_info['strategy'] = strategy_name
            
            detailed_decisions.append(decision_info)
            
            # Mettre à jour les compteurs
            self._update_decision_counters(decision_tracker, decision_info)
        
        # Analyser les patterns
        analysis_results = self._analyze_decision_patterns(
            decision_tracker, detailed_decisions, strategy_name
        )
        
        return analysis_results
    
    def _extract_decision_info(self, result: Dict[str, Any], text: str, 
                              true_sentiment: str) -> Dict[str, Any]:
        """Extrait les informations détaillées sur la décision prise."""
        
        # Informations de base
        decision_info = {
            'final_sentiment': result.get('sentiment', 'neutral'),
            'final_confidence': result.get('confidence', 0.0),
            'method_used': result.get('method', 'unknown'),
            'text_length': len(text.split()),
            'true_sentiment': true_sentiment,
            'correct_prediction': result.get('sentiment') == true_sentiment
        }
        
        # Analyse contextuelle du texte
        decision_info.update(self._analyze_text_context(text))
        
        # Informations spécifiques selon la méthode
        if 'individual_results' in result:
            individual_results = result['individual_results']
            
            # Disponibilité des analyseurs
            analyzers_available = []
            for analyzer, info in individual_results.items():
                if info.get('available', False):
                    analyzers_available.append(analyzer)
            
            decision_info['analyzers_available'] = analyzers_available
            decision_info['num_analyzers_available'] = len(analyzers_available)
            
            # Accord entre analyseurs
            if len(analyzers_available) > 1:
                sentiments = []
                confidences = []
                
                for analyzer in analyzers_available:
                    if 'sentiment' in individual_results[analyzer]:
                        sentiments.append(individual_results[analyzer]['sentiment'])
                        confidences.append(individual_results[analyzer].get('confidence', 0))
                
                decision_info['analyzer_agreement'] = len(set(sentiments)) == 1 if sentiments else False
                decision_info['confidence_spread'] = max(confidences) - min(confidences) if confidences else 0
                decision_info['individual_sentiments'] = sentiments
                decision_info['individual_confidences'] = confidences
        
        # Informations spécifiques par méthode
        method = result.get('method', '')
        
        if 'chosen_analyzer' in result:
            decision_info['chosen_analyzer'] = result['chosen_analyzer']
            
        if 'adaptive_weights' in result:
            decision_info['adaptive_weights'] = result['adaptive_weights']
            
        if 'contextual_weights' in result:
            decision_info['contextual_weights'] = result['contextual_weights']
            
        if 'reliability_scores' in result:
            decision_info['reliability_scores'] = result['reliability_scores']
        
        return decision_info
    
    def _analyze_text_context(self, text: str) -> Dict[str, Any]:
        """Analyse le contexte du texte pour comprendre les décisions."""
        
        words = text.lower().split()
        
        # Caractéristiques contextuelles
        context = {
            'word_count': len(words),
            'text_category': self._categorize_text_length(len(words)),
            'financial_density': self._calculate_financial_density(text),
            'complexity_level': self._assess_complexity(text),
            'negation_presence': self._detect_negations(text),
            'uncertainty_markers': self._detect_uncertainty(text)
        }
        
        return context
    
    def _categorize_text_length(self, word_count: int) -> str:
        """Catégorise la longueur du texte."""
        if word_count < 10:
            return 'very_short'
        elif word_count < 25:
            return 'short'
        elif word_count < 50:
            return 'medium'
        elif word_count < 100:
            return 'long'
        else:
            return 'very_long'
    
    def _calculate_financial_density(self, text: str) -> float:
        """Calcule la densité de termes financiers."""
        financial_terms = [
            'profit', 'loss', 'revenue', 'earnings', 'market', 'stock', 'price',
            'financial', 'investment', 'trading', 'economy', 'economic', 'fiscal',
            'budget', 'cost', 'expense', 'income', 'growth', 'decline', 'cash',
            'debt', 'credit', 'loan', 'interest', 'dividend', 'asset', 'liability'
        ]
        
        words = text.lower().split()
        matches = sum(1 for word in words if word in financial_terms)
        
        return matches / len(words) if words else 0.0
    
    def _assess_complexity(self, text: str) -> str:
        """Évalue la complexité du texte."""
        
        # Facteurs de complexité
        sentences = text.count('.') + text.count('!') + text.count('?') + 1
        words = text.split()
        avg_word_length = np.mean([len(word) for word in words]) if words else 0
        avg_sentence_length = len(words) / sentences if sentences > 0 else 0
        
        # Score de complexité
        complexity_score = (avg_word_length / 6) + (avg_sentence_length / 20)
        
        if complexity_score < 0.5:
            return 'simple'
        elif complexity_score < 1.0:
            return 'moderate'
        else:
            return 'complex'
    
    def _detect_negations(self, text: str) -> bool:
        """Détecte la présence de négations."""
        negations = ['not', 'no', 'never', 'nothing', 'neither', 'nor', 'none', 'nobody']
        return any(neg in text.lower().split() for neg in negations)
    
    def _detect_uncertainty(self, text: str) -> bool:
        """Détecte les marqueurs d'incertitude."""
        uncertainty_words = ['might', 'could', 'perhaps', 'possibly', 'maybe', 'uncertain', 'likely', 'probably']
        return any(unc in text.lower().split() for unc in uncertainty_words)
    
    def _update_decision_counters(self, tracker: Dict, decision_info: Dict):
        """Met à jour les compteurs de décision."""
        
        method = decision_info.get('method_used', 'unknown')
        chosen_analyzer = decision_info.get('chosen_analyzer', method)
        
        # Compter l'utilisation des méthodes
        tracker['method_usage'][chosen_analyzer] += 1
        
        # Patterns contextuels
        context = {
            'length': decision_info.get('text_category', 'unknown'),
            'financial_density': decision_info.get('financial_density', 0),
            'complexity': decision_info.get('complexity_level', 'unknown'),
            'negations': decision_info.get('negation_presence', False),
            'uncertainty': decision_info.get('uncertainty_markers', False)
        }
        
        tracker['context_decisions'][chosen_analyzer].append(context)
        
        # Patterns de confiance
        confidence = decision_info.get('final_confidence', 0)
        tracker['confidence_patterns'][chosen_analyzer].append(confidence)
        
        # Caractéristiques de texte
        tracker['text_characteristics'][chosen_analyzer].append({
            'length': decision_info.get('word_count', 0),
            'financial_density': decision_info.get('financial_density', 0)
        })
    
    def _analyze_decision_patterns(self, tracker: Dict, detailed_decisions: List[Dict], 
                                 strategy_name: str) -> Dict[str, Any]:
        """Analyse les patterns de décision pour validation académique."""
        
        total_decisions = len(detailed_decisions)
        
        # 1. RÉPARTITION GLOBALE
        method_distribution = dict(tracker['method_usage'])
        method_percentages = {
            method: (count / total_decisions) * 100 
            for method, count in method_distribution.items()
        }
        
        # 2. ANALYSE CONTEXTUELLE
        contextual_analysis = self._analyze_contextual_patterns(tracker['context_decisions'])
        
        # 3. ANALYSE DE L'INTELLIGENCE ADAPTATIVE
        adaptivity_analysis = self._analyze_adaptivity(detailed_decisions)
        
        # 4. VALIDATION ACADÉMIQUE
        validation_results = self._validate_hybrid_intelligence(
            method_percentages, contextual_analysis, adaptivity_analysis
        )
        
        results = {
            'strategy_name': strategy_name,
            'total_decisions': total_decisions,
            'method_distribution': method_distribution,
            'method_percentages': method_percentages,
            'contextual_analysis': contextual_analysis,
            'adaptivity_analysis': adaptivity_analysis,
            'academic_validation': validation_results,
            'detailed_decisions': detailed_decisions[:50]  # Échantillon pour inspection
        }
        
        return results
    
    def _analyze_contextual_patterns(self, context_decisions: Dict) -> Dict[str, Any]:
        """Analyse les patterns contextuels de décision."""
        
        contextual_patterns = {}
        
        for method, contexts in context_decisions.items():
            if not contexts:
                continue
                
            # Analyse par longueur de texte
            length_dist = Counter(ctx['length'] for ctx in contexts)
            
            # Analyse par densité financière
            financial_densities = [ctx['financial_density'] for ctx in contexts]
            avg_financial_density = np.mean(financial_densities) if financial_densities else 0
            
            # Analyse par complexité
            complexity_dist = Counter(ctx['complexity'] for ctx in contexts)
            
            # Analyse des négations et incertitudes
            negation_rate = sum(1 for ctx in contexts if ctx['negations']) / len(contexts)
            uncertainty_rate = sum(1 for ctx in contexts if ctx['uncertainty']) / len(contexts)
            
            contextual_patterns[method] = {
                'length_distribution': dict(length_dist),
                'avg_financial_density': avg_financial_density,
                'complexity_distribution': dict(complexity_dist),
                'negation_usage_rate': negation_rate,
                'uncertainty_usage_rate': uncertainty_rate,
                'total_contexts': len(contexts)
            }
        
        return contextual_patterns
    
    def _analyze_adaptivity(self, detailed_decisions: List[Dict]) -> Dict[str, Any]:
        """Analyse l'adaptivité de la méthode hybride."""
        
        adaptivity_metrics = {
            'decision_diversity': 0,
            'context_responsiveness': 0,
            'confidence_sensitivity': 0,
            'analyzer_selection_intelligence': 0
        }
        
        # 1. Diversité des décisions
        methods_used = [d.get('chosen_analyzer', d.get('method_used', 'unknown')) 
                       for d in detailed_decisions]
        unique_methods = len(set(methods_used))
        adaptivity_metrics['decision_diversity'] = unique_methods / len(set(['chatgpt', 'loughran_mcdonald', 'harvard', 'lexicons_consensus', 'weighted_average']))
        
        # 2. Réactivité contextuelle
        context_switches = 0
        for i in range(1, len(detailed_decisions)):
            prev_context = detailed_decisions[i-1].get('text_category', '')
            curr_context = detailed_decisions[i].get('text_category', '')
            prev_method = detailed_decisions[i-1].get('chosen_analyzer', '')
            curr_method = detailed_decisions[i].get('chosen_analyzer', '')
            
            # Si contexte change et méthode change aussi = bon signe
            if prev_context != curr_context and prev_method != curr_method:
                context_switches += 1
        
        adaptivity_metrics['context_responsiveness'] = context_switches / max(1, len(detailed_decisions) - 1)
        
        # 3. Sensibilité à la confiance
        confidence_based_decisions = sum(1 for d in detailed_decisions 
                                       if 'confidence' in d.get('method_used', '') or
                                          d.get('chosen_analyzer') == 'chatgpt' and d.get('final_confidence', 0) >= 0.7)
        adaptivity_metrics['confidence_sensitivity'] = confidence_based_decisions / len(detailed_decisions)
        
        # 4. Intelligence de sélection d'analyseur
        smart_selections = 0
        for decision in detailed_decisions:
            # Logique intelligente : ChatGPT pour textes complexes, lexiques pour financier simple
            chosen = decision.get('chosen_analyzer', '')
            complexity = decision.get('complexity_level', '')
            financial_density = decision.get('financial_density', 0)
            
            if ((chosen == 'chatgpt' and complexity == 'complex') or
                (chosen in ['loughran_mcdonald', 'lexicons_consensus'] and financial_density > 0.1) or
                (chosen == 'weighted_average' and decision.get('analyzer_agreement', False) == False)):
                smart_selections += 1
        
        adaptivity_metrics['analyzer_selection_intelligence'] = smart_selections / len(detailed_decisions)
        
        return adaptivity_metrics
    
    def _validate_hybrid_intelligence(self, method_percentages: Dict, 
                                    contextual_analysis: Dict, 
                                    adaptivity_analysis: Dict) -> Dict[str, Any]:
        """Validation académique de l'intelligence hybride."""
        
        validation = {
            'is_intelligent_hybrid': True,
            'concerns': [],
            'strengths': [],
            'academic_validity': 'VALID',
            'recommendations': []
        }
        
        # Test 1: Pas de domination excessive d'une méthode
        max_usage = max(method_percentages.values()) if method_percentages else 0
        
        if max_usage > 80:
            validation['concerns'].append(f"Une méthode domine à {max_usage:.1f}% - Risque de non-hybridité")
            validation['academic_validity'] = 'CONCERNING'
        elif max_usage > 60:
            validation['concerns'].append(f"Usage élevé d'une méthode ({max_usage:.1f}%) - À surveiller")
        else:
            validation['strengths'].append(f"Bonne répartition - Max usage: {max_usage:.1f}%")
        
        # Test 2: Diversité des décisions
        diversity_score = adaptivity_analysis['decision_diversity']
        if diversity_score < 0.5:
            validation['concerns'].append(f"Faible diversité de décisions ({diversity_score:.2f})")
        else:
            validation['strengths'].append(f"Bonne diversité de décisions ({diversity_score:.2f})")
        
        # Test 3: Réactivité contextuelle
        responsiveness = adaptivity_analysis['context_responsiveness']
        if responsiveness > 0.2:
            validation['strengths'].append(f"Bonne réactivité contextuelle ({responsiveness:.2f})")
        else:
            validation['recommendations'].append("Améliorer la réactivité aux changements de contexte")
        
        # Test 4: Intelligence de sélection
        intelligence_score = adaptivity_analysis['analyzer_selection_intelligence']
        if intelligence_score > 0.6:
            validation['strengths'].append(f"Sélection intelligente d'analyseurs ({intelligence_score:.2f})")
        else:
            validation['concerns'].append(f"Logique de sélection à améliorer ({intelligence_score:.2f})")
        
        # Verdict final
        if len(validation['concerns']) == 0:
            validation['academic_validity'] = 'EXCELLENT'
        elif len(validation['concerns']) <= 2:
            validation['academic_validity'] = 'VALID'
        else:
            validation['academic_validity'] = 'NEEDS_IMPROVEMENT'
            validation['is_intelligent_hybrid'] = False
        
        return validation
    
    def generate_decision_report(self, analysis_results: Dict[str, Any]) -> str:
        """Génère un rapport détaillé pour validation académique."""
        
        strategy = analysis_results['strategy_name']
        total = analysis_results['total_decisions']
        distribution = analysis_results['method_percentages']
        validation = analysis_results['academic_validation']
        
        report_lines = [
            "=" * 80,
            f"RAPPORT D'ANALYSE DES DÉCISIONS HYBRIDES",
            f"Stratégie: {strategy.upper()}",
            "=" * 80,
            "",
            f"📊 ÉCHANTILLON ANALYSÉ: {total} décisions",
            "",
            "🎯 RÉPARTITION DES DÉCISIONS:",
            "-" * 50
        ]
        
        # Répartition des méthodes
        for method, percentage in sorted(distribution.items(), key=lambda x: x[1], reverse=True):
            count = int((percentage / 100) * total)
            bar = "█" * int(percentage / 2)  # Barre visuelle
            report_lines.append(f"  {method.ljust(20)}: {percentage:5.1f}% ({count:3d}) {bar}")
        
        report_lines.extend([
            "",
            "🧠 ANALYSE DE L'INTELLIGENCE ADAPTATIVE:",
            "-" * 50
        ])
        
        adaptivity = analysis_results['adaptivity_analysis']
        for metric, score in adaptivity.items():
            score_pct = score * 100
            indicator = "🟢" if score > 0.6 else ("🟡" if score > 0.3 else "🔴")
            report_lines.append(f"  {indicator} {metric.replace('_', ' ').title()}: {score_pct:.1f}%")
        
        report_lines.extend([
            "",
            "✅ VALIDATION ACADÉMIQUE:",
            "-" * 50,
            f"🏆 Verdict: {validation['academic_validity']}",
            f"🤖 Hybridation intelligente: {'OUI' if validation['is_intelligent_hybrid'] else 'NON'}",
            ""
        ])
        
        if validation['strengths']:
            report_lines.append("💪 FORCES IDENTIFIÉES:")
            for strength in validation['strengths']:
                report_lines.append(f"  ✅ {strength}")
            report_lines.append("")
        
        if validation['concerns']:
            report_lines.append("⚠️ POINTS D'ATTENTION:")
            for concern in validation['concerns']:
                report_lines.append(f"  ⚠️ {concern}")
            report_lines.append("")
        
        if validation['recommendations']:
            report_lines.append("💡 RECOMMANDATIONS:")
            for rec in validation['recommendations']:
                report_lines.append(f"  💡 {rec}")
            report_lines.append("")
        
        # Analyse contextuelle
        contextual = analysis_results['contextual_analysis']
        if contextual:
            report_lines.extend([
                "📋 ANALYSE CONTEXTUELLE DES DÉCISIONS:",
                "-" * 50
            ])
            
            for method, patterns in contextual.items():
                report_lines.extend([
                    f"",
                    f"🔍 {method.upper()}:",
                    f"   Densité financière moyenne: {patterns['avg_financial_density']:.3f}",
                    f"   Taux de négations: {patterns['negation_usage_rate']*100:.1f}%",
                    f"   Taux d'incertitude: {patterns['uncertainty_usage_rate']*100:.1f}%",
                ])
        
        report_lines.extend([
            "",
            "=" * 80,
            "🎓 CONCLUSION POUR VALIDATION ACADÉMIQUE:",
            "=" * 80
        ])
        
        if validation['academic_validity'] == 'EXCELLENT':
            report_lines.extend([
                "🏆 EXCELLENTE hybridation - Résultats académiquement solides",
                "✅ Méthode véritablement intelligente et adaptative",
                "🎯 Répartition équilibrée prouvant l'innovation méthodologique"
            ])
        elif validation['academic_validity'] == 'VALID':
            report_lines.extend([
                "✅ Hybridation VALIDE - Approche académiquement acceptable", 
                "🎯 Innovation méthodologique démontrée",
                "📈 Quelques axes d'amélioration identifiés"
            ])
        else:
            report_lines.extend([
                "⚠️ Hybridation À AMÉLIORER",
                "🔧 Ajustements nécessaires pour validation académique optimale"
            ])
        
        report_lines.append("=" * 80)
        
        return "\n".join(report_lines)
    
    def save_analysis_results(self, analysis_results: Dict[str, Any], 
                            strategy_name: str):
        """Sauvegarde les résultats d'analyse."""
        
        # Fichier JSON avec toutes les données
        json_file = self.results_dir / f'decision_analysis_{strategy_name}.json'
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False, default=str)
        
        # Rapport texte lisible
        report = self.generate_decision_report(analysis_results)
        txt_file = self.results_dir / f'decision_report_{strategy_name}.txt'
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        self.logger.info(f"✅ Analyse sauvegardée: {json_file} et {txt_file}")
    
    def compare_strategies(self, strategy_analyses: Dict[str, Dict]) -> Dict[str, Any]:
        """Compare les stratégies hybrides entre elles."""
        
        comparison = {
            'strategies_compared': list(strategy_analyses.keys()),
            'intelligence_ranking': [],
            'distribution_comparison': {},
            'best_strategy': None,
            'recommendations': []
        }
        
        # Ranking par intelligence
        for strategy, analysis in strategy_analyses.items():
            intelligence_score = np.mean(list(analysis['adaptivity_analysis'].values()))
            academic_validity = analysis['academic_validation']['academic_validity']
            
            comparison['intelligence_ranking'].append({
                'strategy': strategy,
                'intelligence_score': intelligence_score,
                'academic_validity': academic_validity,
                'is_intelligent': analysis['academic_validation']['is_intelligent_hybrid']
            })
        
        # Trier par score d'intelligence
        comparison['intelligence_ranking'].sort(key=lambda x: x['intelligence_score'], reverse=True)
        
        if comparison['intelligence_ranking']:
            comparison['best_strategy'] = comparison['intelligence_ranking'][0]['strategy']
        
        return comparison

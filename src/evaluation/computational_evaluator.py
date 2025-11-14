"""Module d'évaluation des performances computationnelles."""

import time
import psutil
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
import logging
import functools
from datetime import datetime

class ComputationalPerformanceEvaluator:
    """
    Évaluateur des performances computationnelles pour analyse de sentiment.
    
    Justification: L'efficacité computationnelle est cruciale pour le déploiement
    industriel. Cette classe quantifie le trade-off performance/coût en temps réel.
    """
    
    def __init__(self):
        """Initialise l'évaluateur de performances."""
        self.logger = logging.getLogger(__name__)
        self.performance_logs = []
        
        # Estimation des coûts API (en USD)
        self.api_costs = {
            'chatgpt-4o-mini': 0.00015,  # Par 1K tokens input
            'chatgpt-4o': 0.0025,       # Par 1K tokens input
        }
    
    def measure_inference_time(self, analyzer, texts: List[str]) -> Dict[str, float]:
        """
        Mesure les temps d'inférence.
        
        Args:
            analyzer: Analyseur à évaluer
            texts: Textes de test
            
        Returns:
            Métriques de temps d'inférence
        """
        self.logger.info(f"Mesure temps d'inférence sur {len(texts)} textes")
        
        inference_times = []
        
        for i, text in enumerate(texts):
            start_time = time.perf_counter()
            
            try:
                result = analyzer.analyze_sentiment(text)
                end_time = time.perf_counter()
                
                inference_time = end_time - start_time
                inference_times.append(inference_time)
                
                if i % 50 == 0:
                    self.logger.info(f"Progression: {i+1}/{len(texts)}")
                    
            except Exception as e:
                self.logger.error(f"Erreur inférence texte {i}: {e}")
                inference_times.append(float('inf'))
        
        # Calcul des statistiques
        valid_times = [t for t in inference_times if t != float('inf')]
        
        if not valid_times:
            return {'error': 'Aucune inférence réussie'}
        
        time_metrics = {
            'total_inference_time': sum(valid_times),
            'avg_inference_time': np.mean(valid_times),
            'median_inference_time': np.median(valid_times),
            'min_inference_time': np.min(valid_times),
            'max_inference_time': np.max(valid_times),
            'std_inference_time': np.std(valid_times),
            'throughput_per_second': len(valid_times) / sum(valid_times) if sum(valid_times) > 0 else 0,
            'successful_inferences': len(valid_times),
            'failed_inferences': len(texts) - len(valid_times)
        }
        
        return time_metrics
    
    def measure_memory_usage(self, analyzer, texts: List[str]) -> Dict[str, float]:
        """
        Mesure l'utilisation mémoire.
        
        Args:
            analyzer: Analyseur à évaluer
            texts: Textes de test
            
        Returns:
            Métriques d'utilisation mémoire
        """
        self.logger.info("Mesure utilisation mémoire")
        
        # Mesure mémoire initiale
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        memory_snapshots = [initial_memory]
        
        # Mesures pendant l'inférence
        for i, text in enumerate(texts[:50]):  # Limiter pour performance
            try:
                analyzer.analyze_sentiment(text)
                
                # Snapshot mémoire toutes les 10 inférences
                if i % 10 == 0:
                    current_memory = process.memory_info().rss / 1024 / 1024
                    memory_snapshots.append(current_memory)
                    
            except Exception as e:
                self.logger.error(f"Erreur mesure mémoire: {e}")
        
        # Mesure mémoire finale
        final_memory = process.memory_info().rss / 1024 / 1024
        memory_snapshots.append(final_memory)
        
        memory_metrics = {
            'initial_memory_mb': initial_memory,
            'final_memory_mb': final_memory,
            'peak_memory_mb': max(memory_snapshots),
            'memory_increase_mb': final_memory - initial_memory,
            'avg_memory_mb': np.mean(memory_snapshots),
            'memory_snapshots': memory_snapshots
        }
        
        return memory_metrics
    
    def estimate_api_costs(self, analyzer, texts: List[str], 
                          model_type: str = 'chatgpt-4o-mini') -> Dict[str, float]:
        """
        Estime les coûts d'API.
        
        Args:
            analyzer: Analyseur utilisant des APIs
            texts: Textes à analyser
            model_type: Type de modèle pour estimation coût
            
        Returns:
            Estimation des coûts
        """
        self.logger.info("Estimation coûts API")
        
        # Estimation du nombre de tokens
        total_chars = sum(len(text) for text in texts)
        estimated_tokens = total_chars / 4  # Approximation: 1 token ≈ 4 caractères
        
        # Coût par 1K tokens
        cost_per_1k_tokens = self.api_costs.get(model_type, 0.0001)
        
        # Calculs de coût
        total_cost = (estimated_tokens / 1000) * cost_per_1k_tokens
        cost_per_text = total_cost / len(texts) if texts else 0
        
        cost_metrics = {
            'estimated_total_tokens': estimated_tokens,
            'estimated_total_cost_usd': total_cost,
            'cost_per_text_usd': cost_per_text,
            'cost_per_1k_tokens_usd': cost_per_1k_tokens,
            'model_type': model_type,
            'total_texts': len(texts)
        }
        
        return cost_metrics
    
    def estimate_energy_consumption(self, inference_times: List[float],
                                  gpu_power_watts: float = 150) -> Dict[str, float]:
        """
        Estime la consommation énergétique.
        
        Args:
            inference_times: Temps d'inférence mesurés
            gpu_power_watts: Puissance GPU estimée
            
        Returns:
            Estimation consommation énergétique
        """
        total_time_hours = sum(inference_times) / 3600
        cpu_power_watts = 50  # Estimation conservatrice
        
        # Calculs énergétiques
        total_power_watts = gpu_power_watts + cpu_power_watts
        total_energy_kwh = total_power_watts * total_time_hours / 1000
        
        # Coût énergétique (estimation: 0.12 USD/kWh)
        energy_cost_usd = total_energy_kwh * 0.12
        
        energy_metrics = {
            'total_inference_time_hours': total_time_hours,
            'estimated_power_consumption_watts': total_power_watts,
            'estimated_energy_consumption_kwh': total_energy_kwh,
            'estimated_energy_cost_usd': energy_cost_usd,
            'energy_per_inference_wh': (total_energy_kwh * 1000) / len(inference_times) if inference_times else 0
        }
        
        return energy_metrics
    
    def comprehensive_performance_evaluation(self, analyzer, 
                                           test_texts: List[str],
                                           analyzer_name: str = "Unknown") -> Dict[str, Any]:
        """
        Évaluation complète des performances computationnelles.
        
        Args:
            analyzer: Analyseur à évaluer
            test_texts: Textes de test
            analyzer_name: Nom de l'analyseur
            
        Returns:
            Rapport complet de performances
        """
        self.logger.info(f"=== ÉVALUATION PERFORMANCE: {analyzer_name} ===")
        
        # 1. Mesure temps d'inférence
        time_metrics = self.measure_inference_time(analyzer, test_texts[:100])
        
        # 2. Mesure utilisation mémoire
        memory_metrics = self.measure_memory_usage(analyzer, test_texts[:50])
        
        # 3. Estimation coûts API (si applicable)
        api_costs = self.estimate_api_costs(analyzer, test_texts)
        
        # 4. Estimation consommation énergétique
        if 'error' not in time_metrics:
            inference_times = [time_metrics['avg_inference_time']] * len(test_texts[:100])
            energy_metrics = self.estimate_energy_consumption(inference_times)
        else:
            energy_metrics = {'error': 'Pas de temps d\'inférence valides'}
        
        # 5. Calcul d'efficacité globale
        efficiency_score = self._calculate_efficiency_score(time_metrics, memory_metrics)
        
        # 6. Compilation du rapport
        performance_report = {
            'analyzer_name': analyzer_name,
            'evaluation_timestamp': datetime.now().isoformat(),
            'test_dataset_size': len(test_texts),
            'timing_metrics': time_metrics,
            'memory_metrics': memory_metrics,
            'cost_metrics': api_costs,
            'energy_metrics': energy_metrics,
            'efficiency_score': efficiency_score,
            'performance_assessment': self._assess_performance_level(efficiency_score)
        }
        
        # Enregistrer dans l'historique
        self.performance_logs.append(performance_report)
        
        return performance_report
    
    def _calculate_efficiency_score(self, time_metrics: Dict, 
                                  memory_metrics: Dict) -> float:
        """
        Calcule un score d'efficacité global.
        
        Args:
            time_metrics: Métriques de temps
            memory_metrics: Métriques de mémoire
            
        Returns:
            Score d'efficacité (0-1)
        """
        if 'error' in time_metrics or 'error' in memory_metrics:
            return 0.0
        
        # Facteurs d'efficacité
        speed_factor = min(1.0, 1.0 / max(time_metrics.get('avg_inference_time', 1), 0.001))
        memory_factor = min(1.0, 100 / max(memory_metrics.get('peak_memory_mb', 100), 1))
        throughput_factor = min(1.0, time_metrics.get('throughput_per_second', 0) / 10)
        
        # Score pondéré
        efficiency_score = (
            0.5 * speed_factor +
            0.3 * memory_factor +
            0.2 * throughput_factor
        )
        
        return efficiency_score
    
    def _assess_performance_level(self, efficiency_score: float) -> str:
        """Évalue le niveau de performance."""
        if efficiency_score >= 0.8:
            return "EXCELLENTE - Très efficace"
        elif efficiency_score >= 0.6:
            return "BONNE - Efficacité satisfaisante"
        elif efficiency_score >= 0.4:
            return "CORRECTE - Efficacité modérée"
        else:
            return "FAIBLE - Optimisation nécessaire"
    
    def compare_analyzers_performance(self, analyzers_results: List[Dict[str, Any]]) -> str:
        """
        Compare les performances de plusieurs analyseurs.
        
        Args:
            analyzers_results: Liste des résultats d'évaluation
            
        Returns:
            Rapport de comparaison
        """
        if not analyzers_results:
            return "Aucun résultat à comparer"
        
        # Tri par score d'efficacité
        sorted_results = sorted(
            analyzers_results, 
            key=lambda x: x.get('efficiency_score', 0), 
            reverse=True
        )
        
        report_lines = [
            "=" * 80,
            "COMPARAISON DES PERFORMANCES COMPUTATIONNELLES",
            "=" * 80,
            ""
        ]
        
        for i, result in enumerate(sorted_results):
            rank = i + 1
            name = result.get('analyzer_name', 'Unknown')
            efficiency = result.get('efficiency_score', 0)
            
            time_metrics = result.get('timing_metrics', {})
            avg_time = time_metrics.get('avg_inference_time', 0)
            throughput = time_metrics.get('throughput_per_second', 0)
            
            memory_metrics = result.get('memory_metrics', {})
            peak_memory = memory_metrics.get('peak_memory_mb', 0)
            
            cost_metrics = result.get('cost_metrics', {})
            cost_per_text = cost_metrics.get('cost_per_text_usd', 0)
            
            marker = " 🏆" if rank == 1 else ""
            
            report_lines.extend([
                f"{rank}. {name.upper()}{marker}:",
                f"   Score d'efficacité: {efficiency:.3f}",
                f"   Temps moyen: {avg_time:.4f}s",
                f"   Throughput: {throughput:.2f} textes/sec",
                f"   Mémoire pic: {peak_memory:.1f} MB",
                f"   Coût par texte: ${cost_per_text:.6f}",
                ""
            ])
        
        # Résumé
        best_analyzer = sorted_results[0]['analyzer_name']
        report_lines.extend([
            f"🏆 MEILLEUR ANALYSEUR: {best_analyzer}",
            f"⚡ Score d'efficacité: {sorted_results[0]['efficiency_score']:.3f}",
            "",
            "=" * 80,
            f"Comparaison générée: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 80
        ])
        
        return "\n".join(report_lines)

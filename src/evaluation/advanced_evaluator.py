"""Évaluateur avancé pour les analyses hybrides."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any
from pathlib import Path

class AdvancedSentimentEvaluator:
    """Évaluateur avancé pour comparer toutes les méthodes."""
    
    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
        
    def create_comprehensive_comparison(self, results: Dict[str, Any]):
        """Crée une comparaison complète de tous les analyseurs."""
        
        # Extraction des métriques
        comparison_data = []
        
        # Analyseurs individuels
        for analyzer in ['loughran_mcdonald', 'harvard_iv4', 'chatgpt']:
            if analyzer in results and results[analyzer]:
                metrics = results[analyzer]['metrics']
                comparison_data.append({
                    'Method': analyzer.replace('_', '-').title(),
                    'Type': 'Individual',
                    'Accuracy': metrics['accuracy'],
                    'F1-Score': metrics['weighted_avg']['f1'],
                    'Precision': metrics['weighted_avg']['precision'],
                    'Recall': metrics['weighted_avg']['recall']
                })
        
        # Analyseurs hybrides
        if 'hybrid_analyses' in results:
            for strategy, result in results['hybrid_analyses'].items():
                if 'metrics' in result:
                    metrics = result['metrics']
                    comparison_data.append({
                        'Method': f"Hybrid-{strategy.replace('_', '-').title()}",
                        'Type': 'Hybrid',
                        'Accuracy': metrics['accuracy'],
                        'F1-Score': metrics['weighted_avg']['f1'],
                        'Precision': metrics['weighted_avg']['precision'],
                        'Recall': metrics['weighted_avg']['recall']
                    })
        
        df_comparison = pd.DataFrame(comparison_data)
        
        # Visualisation
        self._plot_comprehensive_comparison(df_comparison)
        
        return df_comparison
    
    def _plot_comprehensive_comparison(self, df: pd.DataFrame):
        """Crée les graphiques de comparaison."""
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Comparaison Complète des Méthodes d\'Analyse de Sentiment', 
                     fontsize=16, fontweight='bold')
        
        metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
        colors = ['lightblue', 'lightcoral', 'lightgreen', 'lightyellow']
        
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax = axes[i//2, i%2]
            
            # Trier par performance
            df_sorted = df.sort_values(metric, ascending=True)
            
            bars = ax.barh(df_sorted['Method'], df_sorted[metric], color=color)
            ax.set_title(f'{metric} par Méthode')
            ax.set_xlabel(metric)
            ax.set_xlim(0, 1)
            
            # Ajouter les valeurs sur les barres
            for bar, value in zip(bars, df_sorted[metric]):
                ax.text(value + 0.01, bar.get_y() + bar.get_height()/2, 
                       f'{value:.3f}', va='center')
            
            # Colorer différemment les méthodes hybrides
            for j, (bar, method_type) in enumerate(zip(bars, df_sorted['Type'])):
                if method_type == 'Hybrid':
                    bar.set_edgecolor('red')
                    bar.set_linewidth(2)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'comprehensive_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_hybrid_strategies(self, hybrid_results: Dict[str, Any]):
        """Analyse détaillée des stratégies hybrides."""
        
        strategy_performance = {}
        
        for strategy, result in hybrid_results.items():
            if 'metrics' in result:
                strategy_performance[strategy] = {
                    'accuracy': result['metrics']['accuracy'],
                    'f1_weighted': result['metrics']['weighted_avg']['f1'],
                    'sample_size': result.get('sample_size', 0)
                }
        
        # Graphique radar des performances
        self._create_radar_chart(strategy_performance)
        
        return strategy_performance
    
    def _create_radar_chart(self, performance_data: Dict):
        """Crée un graphique radar pour les stratégies hybrides."""
        
        categories = ['Accuracy', 'F1-Score', 'Consistency']
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # Fermer le cercle
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(performance_data)))
        
        for i, (strategy, data) in enumerate(performance_data.items()):
            values = [
                data['accuracy'],
                data['f1_weighted'],
                1 - abs(data['accuracy'] - data['f1_weighted'])  # Mesure de consistance
            ]
            values += values[:1]  # Fermer le cercle
            
            ax.plot(angles, values, 'o-', linewidth=2, 
                   label=strategy.replace('_', ' ').title(), color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Performance des Stratégies Hybrides', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'hybrid_strategies_radar.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()

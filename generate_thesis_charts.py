#!/usr/bin/env python3
"""
Générateur de graphiques professionnel pour la thèse - SANS DONNÉES EN DUR
Utilise la configuration centralisée et les données réelles des résultats
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import json
from pathlib import Path
from thesis_config import CONFIG

# Configuration graphiques professionnelle
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': 11,
    'font.family': 'Arial',
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.figsize': (10, 6),
    'axes.grid': True,
    'grid.alpha': 0.3
})

class ThesisVisualization:
    """Générateur de tous les graphiques de la thèse avec données dynamiques"""
    
    def __init__(self):
        self.colors = {
            'lexicon_baseline': '#2E86AB',      # Bleu pour baselines
            'llm_pure': '#A23B72',             # Rouge pour ChatGPT pur
            'finbert_color': '#9C27B0',        # Violet pour FinBERT
            'hybrid_optimal': '#F18F01',       # Orange pour stratégies optimales
            'hybrid_other': '#C73E1D',         # Rouge foncé pour autres hybrides
            'neutral': '#8B8B8D',              # Gris pour neutre
            'success': '#4CAF50',              # Vert pour succès
            'warning': '#FF9800',              # Orange pour avertissement
            'error': '#F44336'                 # Rouge pour erreur
        }
        self.load_data()
    
    def load_data(self):
        """Charge toutes les données depuis les fichiers de résultats"""
        try:
            # Charger les résultats principaux
            results_dir = Path("results")
            
            with open(results_dir / "hybrid_analyses_optimized.json", 'r') as f:
                self.main_results = json.load(f)
            
            # Charger résultats externes si disponibles
            external_file = results_dir / "external_validation_results.json"
            if external_file.exists():
                with open(external_file, 'r') as f:
                    self.external_results = json.load(f)
            else:
                self.external_results = {}
                
            # Charger données MASTER si disponibles
            master_file = results_dir / "MASTER_THESIS_RESULTS.json"
            if master_file.exists():
                with open(master_file, 'r') as f:
                    master_data = json.load(f)
                    # Intégrer les baselines
                    if 'base_analysis_results' in master_data:
                        self.main_results.update(master_data['base_analysis_results'])
                        
            print(f"✅ Données chargées: {len(self.main_results)} stratégies")
            
        except Exception as e:
            print(f"❌ Erreur chargement données: {e}")
            self.main_results = {}
            self.external_results = {}
    
    def extract_strategy_data(self):
        """Extrait les données clés pour tous les graphiques"""
        data = []
        
        for strategy_key, strategy_data in self.main_results.items():
            if 'decision_analysis' in strategy_key:
                continue
                
            # Données de base
            accuracy = strategy_data.get('accuracy', 0) * 100 if strategy_data.get('accuracy', 0) <= 1 else strategy_data.get('accuracy', 0)
            precision = strategy_data.get('precision', 0)
            recall = strategy_data.get('recall', 0)
            f1_score = strategy_data.get('f1_score', 0)
            
            # Calcul coût et usage API dynamique
            from generate_thesis_tables_COMPLETE import get_chatgpt_usage, calculate_cost
            
            decision_tracking = strategy_data.get('decision_tracking', {})
            api_usage = get_chatgpt_usage(strategy_key, decision_tracking)
            total_cost = calculate_cost(api_usage)
            
            # Données externes si disponibles
            external_accuracy = None
            if strategy_key in self.external_results:
                ext_data = self.external_results[strategy_key]
                external_accuracy = ext_data.get('accuracy', 0) * 100 if ext_data.get('accuracy', 0) <= 1 else ext_data.get('accuracy', 0)
            
            # Dégradation
            degradation = None
            if external_accuracy is not None:
                degradation = accuracy - external_accuracy
            
            # Catégorisation de la stratégie
            strategy_category = self._categorize_strategy(strategy_key)
            
            data.append({
                'strategy': strategy_key,
                'display_name': self._format_strategy_name(strategy_key),
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score * 100,  # Conversion en pourcentage
                'api_usage': api_usage,
                'total_cost': total_cost,
                'external_accuracy': external_accuracy,
                'degradation': degradation,
                'category': strategy_category,
                'color': self._get_strategy_color(strategy_category, strategy_key)
            })
        
        return pd.DataFrame(data)
    
    def _categorize_strategy(self, strategy_key):
        """Catégorise les stratégies pour le graphique"""
        if strategy_key in ['loughran_mcdonald', 'harvard_iv4']:
            return 'baseline'
        elif strategy_key in ['chatgpt', 'finbert']:
            return 'pure_llm'
        elif strategy_key in ['confidence_based', 'ai_enhanced']:
            return 'hybrid_optimal'
        else:
            return 'hybrid_other'
    
    def _get_strategy_color(self, category, strategy_key):
        """Retourne la couleur appropriée pour chaque stratégie"""
        if category == 'baseline':
            return self.colors['lexicon_baseline']
        elif category == 'pure_llm':
            if strategy_key == 'finbert':
                return self.colors['finbert_color']  # Violet pour FinBERT
            else:
                return self.colors['llm_pure']  # Rouge pour ChatGPT
        elif category == 'hybrid_optimal':
            if strategy_key == 'confidence_based':
                return self.colors['success']  # Vert pour l'optimal
            else:
                return self.colors['hybrid_optimal']
        else:
            return self.colors['hybrid_other']
    
    def _format_strategy_name(self, strategy_key):
        """Formate les noms de stratégies pour affichage"""
        name_mapping = {
            'loughran_mcdonald': 'Loughran-McDonald',
            'harvard_iv4': 'Harvard IV-4',
            'chatgpt': 'ChatGPT',
            'finbert': 'FinBERT',
            'confidence_based': 'Confidence-Based',
            'ai_enhanced': 'AI-Enhanced',
            'meta_learning': 'Meta-Learning',
            'smart_hybrid': 'Smart Hybrid',
            'multi_lexicon_fusion': 'Multi-Lexicon Fusion'
        }
        return name_mapping.get(strategy_key, strategy_key.replace('_', ' ').title())
    
    def create_cost_accuracy_scatter(self, save_path="figure_5_1_cost_accuracy.png"):
        """Figure 5.1: Cost-Accuracy Trade-off Scatter Plot"""
        
        df = self.extract_strategy_data()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Markers différents par catégorie
        markers = {
            'baseline': 'o',          # Circle
            'pure_llm': '*',          # Star  
            'hybrid_optimal': 'D',    # Diamond
            'hybrid_other': '^'       # Triangle
        }
        
        sizes = {
            'baseline': 80,
            'pure_llm': 150,
            'hybrid_optimal': 120,
            'hybrid_other': 100
        }
        
        # Tracer chaque stratégie
        for _, row in df.iterrows():
            marker = markers[row['category']]
            size = sizes[row['category']]
            
            scatter = ax.scatter(row['total_cost'], row['accuracy'], 
                               c=row['color'], marker=marker, s=size,
                               alpha=0.8, edgecolors='black', linewidth=1)
            
            # Annotations pour points clés
            if row['strategy'] == 'confidence_based':
                ax.annotate('Optimal Trade-off', 
                           xy=(row['total_cost'], row['accuracy']),
                           xytext=(10, 10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
            elif row['strategy'] == 'chatgpt':
                ax.annotate('Highest Cost', 
                           xy=(row['total_cost'], row['accuracy']),
                           xytext=(-15, 15), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
            elif row['strategy'] == 'finbert':
                ax.annotate('Cost-Free Excellence', 
                           xy=(row['total_cost'], row['accuracy']),
                           xytext=(15, -10), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='mediumpurple', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
            elif row['strategy'] == 'multi_lexicon_fusion':
                ax.annotate('Best Cost Savings', 
                           xy=(row['total_cost'], row['accuracy']),
                           xytext=(10, -15), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.7),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        # Configuration des axes
        ax.set_xlabel('Total Cost ($)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax.set_title(f'Cost-Accuracy Trade-off Analysis\\nFinance-PhraseBank Test Set (n={CONFIG.TOTAL_SAMPLES})', 
                     fontsize=14, fontweight='bold', pad=20)
        
        # Légende personnalisée
        legend_elements = [
            plt.scatter([], [], c=self.colors['lexicon_baseline'], marker='o', s=80, label='Lexicon Baselines'),
            plt.scatter([], [], c=self.colors['llm_pure'], marker='*', s=150, label='Pure LLM'),
            plt.scatter([], [], c=self.colors['success'], marker='D', s=120, label='Optimal Hybrid'),
            plt.scatter([], [], c=self.colors['hybrid_other'], marker='^', s=100, label='Other Hybrids')
        ]
        ax.legend(handles=legend_elements, loc='upper left', frameon=True, fancybox=True, shadow=True)
        
        # Grille et style
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-0.2, max(df['total_cost']) * 1.1)
        ax.set_ylim(50, max(df['accuracy']) * 1.05)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé: {save_path}")
        return fig, ax
    
    def create_performance_bar_chart(self, save_path="figure_5_2_performance_bars.png"):
        """Figure 5.2: Performance Comparison Bar Chart"""
        
        df = self.extract_strategy_data()
        
        # Trier par performance pour une meilleure lisibilité
        df_sorted = df.sort_values('accuracy')
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Largeur des barres
        x = np.arange(len(df_sorted))
        width = 0.25
        
        # Créer les barres groupées
        bars1 = ax.bar(x - width, df_sorted['accuracy'], width, 
                      label='Accuracy (%)', color=self.colors['lexicon_baseline'], alpha=0.8)
        bars2 = ax.bar(x, df_sorted['f1_score'], width, 
                      label='F1-Score (%)', color=self.colors['success'], alpha=0.8)
        bars3 = ax.bar(x + width, df_sorted['api_usage'], width, 
                      label='API Usage (%)', color=self.colors['warning'], alpha=0.8)
        
        # Mise en évidence de Confidence-Based
        conf_idx = df_sorted[df_sorted['strategy'] == 'confidence_based'].index
        if len(conf_idx) > 0:
            idx = list(df_sorted.index).index(conf_idx[0])
            for bars in [bars1, bars2, bars3]:
                bars[idx].set_edgecolor('red')
                bars[idx].set_linewidth(3)
        
        # Configuration
        ax.set_xlabel('Strategies', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
        ax.set_title('Performance Metrics Comparison Across All Strategies', 
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(df_sorted['display_name'], rotation=45, ha='right')
        ax.legend(frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 110)
        
        # Annotations des valeurs
        def add_value_labels(bars):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}',
                          xy=(bar.get_x() + bar.get_width() / 2, height),
                          xytext=(0, 3), textcoords="offset points",
                          ha='center', va='bottom', fontsize=8)
        
        add_value_labels(bars1)
        add_value_labels(bars2)
        add_value_labels(bars3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé: {save_path}")
        return fig, ax
    
    def create_external_validation_chart(self, save_path="figure_5_3_external_validation.png"):
        """Figure 5.3: External Validation - Generalization Analysis"""
        
        df = self.extract_strategy_data()
        
        # Filtrer seulement les stratégies avec données externes
        df_ext = df.dropna(subset=['external_accuracy'])
        
        if len(df_ext) == 0:
            print("⚠️ Pas de données de validation externe disponibles")
            return None, None
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(df_ext))
        width = 0.35
        
        # Barres groupées
        bars1 = ax.bar(x - width/2, df_ext['accuracy'], width, 
                      label='Finance-PhraseBank', color=self.colors['lexicon_baseline'], alpha=0.8)
        bars2 = ax.bar(x + width/2, df_ext['external_accuracy'], width, 
                      label='FiQA (External)', color=self.colors['error'], alpha=0.8)
        
        # Lignes de dégradation
        for i, (_, row) in enumerate(df_ext.iterrows()):
            ax.plot([i-width/2+width/2, i+width/2-width/2], 
                   [row['accuracy'], row['external_accuracy']], 
                   'k--', alpha=0.5, linewidth=1)
            
            # Annotation de dégradation
            mid_x = i
            mid_y = (row['accuracy'] + row['external_accuracy']) / 2
            ax.annotate(f'-{row["degradation"]:.1f}pp', 
                       xy=(mid_x, mid_y), ha='center', va='center',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8),
                       fontsize=9, fontweight='bold')
        
        # Zone de dégradation acceptable
        ax.axhspan(df_ext['accuracy'].min()-5, df_ext['accuracy'].max(), 
                  alpha=0.1, color='green', label='Acceptable Range (<5pp degradation)')
        
        # Configuration
        ax.set_xlabel('Strategies', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax.set_title('Generalization Performance: Finance-PhraseBank vs FiQA', 
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(df_ext['display_name'], rotation=45, ha='right')
        ax.legend(frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé: {save_path}")
        return fig, ax
    
    def create_all_priority_charts(self):
        """Créer tous les graphiques prioritaires"""
        
        print("🎨 === GÉNÉRATION DES GRAPHIQUES DE THÈSE ===\n")
        
        # Vérifier les données
        if not self.main_results:
            print("❌ Aucune donnée disponible")
            return
        
        df = self.extract_strategy_data()
        print(f"📊 {len(df)} stratégies détectées:")
        for _, row in df.iterrows():
            print(f"   • {row['display_name']}: {row['accuracy']:.1f}% acc, ${row['total_cost']:.2f}")
        
        print("\n📈 GÉNÉRATION EN COURS:")
        
        # Graphique 1 (PRIORITÉ MAXIMALE)
        print("1️⃣ Cost-Accuracy Scatter Plot...")
        self.create_cost_accuracy_scatter()
        
        # Graphique 2 (PRIORITÉ HAUTE)
        print("2️⃣ Performance Bar Chart...")
        self.create_performance_bar_chart()
        
        # Graphique 3 (PRIORITÉ HAUTE)
        print("3️⃣ External Validation Chart...")
        self.create_external_validation_chart()
        
        print("\n🎉 GÉNÉRATION TERMINÉE!")
        print("📁 Tous les graphiques sont sauvegardés au format PNG haute résolution (300 DPI)")
        print("📋 Graphiques prêts pour insertion dans la thèse!")

def main():
    """Fonction principale"""
    try:
        vis = ThesisVisualization()
        vis.create_all_priority_charts()
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
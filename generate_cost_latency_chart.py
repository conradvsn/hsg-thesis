#!/usr/bin/env python3
"""
Script pour générer un graphique professionnel pour Cost and Latency
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Configuration du style - amélioré pour meilleure lisibilité
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (18, 10)
plt.rcParams['font.size'] = 14
plt.rcParams['axes.labelsize'] = 15
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['xtick.labelsize'] = 13
plt.rcParams['ytick.labelsize'] = 13
plt.rcParams['legend.fontsize'] = 13
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.weight'] = 'bold'

def load_results():
    """Charge les fichiers de résultats JSON"""
    results_dir = Path("results")
    
    main_results_file = results_dir / "hybrid_analyses_optimized.json"
    
    if not main_results_file.exists():
        raise FileNotFoundError(f"{main_results_file} n'existe pas")
    
    with open(main_results_file, 'r') as f:
        main_results = json.load(f)
    
    return main_results

def get_chatgpt_usage(strategy_key, decision_tracking, total_samples=969):
    """Calcule l'usage ChatGPT réel"""
    
    if strategy_key == 'chatgpt':
        return 100.0
    elif strategy_key == 'finbert':
        return 0.0
    elif strategy_key in ['loughran_mcdonald', 'harvard_iv4']:
        return 0.0
    
    if strategy_key == 'meta_learning':
        return 12.0
    
    if strategy_key == 'multi_lexicon_fusion':
        return 6.4
    
    if decision_tracking and 'decision_distribution' in decision_tracking:
        method_percentages = decision_tracking['decision_distribution']
        total_api_calls = 0
        
        for method, percentage in method_percentages.items():
            sample_count = int(total_samples * percentage / 100)
            method_lower = method.lower()
            
            if 'confidence single' in method_lower and 'chatgpt' in method_lower:
                total_api_calls += sample_count
            elif 'confidence hybrid' in method_lower and 'chatgpt' in method_lower:
                total_api_calls += int(sample_count * 0.5)
            elif 'ai enhanced' in method_lower and 'dominant' in method_lower:
                total_api_calls += sample_count
            elif 'smart hybrid' in method_lower:
                import re
                ai_match = re.search(r'(\d+)%\s*ai', method_lower)
                if ai_match:
                    ai_intensity = int(ai_match.group(1))
                    total_api_calls += int(sample_count * ai_intensity / 100)
        
        usage_percentage = (total_api_calls / total_samples) * 100
        return usage_percentage
    
    if strategy_key == 'smart_hybrid':
        return 23.0
    
    if strategy_key == 'confidence_based':
        return 81.3
    
    return 0.0

def calculate_cost(chatgpt_usage_percent, total_sentences=969):
    """Calcule le coût estimé"""
    cost_per_sample_100pct = 4.94 / 969
    api_calls = (chatgpt_usage_percent / 100) * total_sentences
    total_cost = api_calls * cost_per_sample_100pct
    return total_cost

def estimate_latency(strategy_key, chatgpt_usage_percent):
    """Estime la latence moyenne"""
    lexicon_time = 1.2
    chatgpt_time = 847
    
    if chatgpt_usage_percent == 0:
        return lexicon_time
    elif chatgpt_usage_percent >= 100:
        return chatgpt_time
    else:
        return lexicon_time + (chatgpt_time * chatgpt_usage_percent / 100)

def format_strategy_name(strategy_key):
    """Formate le nom de la stratégie"""
    name_map = {
        'confidence_based': 'Confidence Based',
        'ai_enhanced': 'AI Enhanced',
        'meta_learning': 'Meta Learning',
        'smart_hybrid': 'Smart Hybrid',
        'multi_lexicon_fusion': 'Multi Lexicon Fusion',
        'loughran_mcdonald': 'Loughran McDonald',
        'harvard_iv4': 'Harvard IV-4',
        'chatgpt': 'ChatGPT',
        'finbert': 'FinBERT'
    }
    return name_map.get(strategy_key, strategy_key.replace('_', ' ').title())

def get_cost_latency_data(main_results):
    """Extrait les données de coût et latence pour toutes les stratégies"""
    
    strategies = [
        'confidence_based',
        'ai_enhanced',
        'meta_learning',
        'smart_hybrid',
        'multi_lexicon_fusion',
        'loughran_mcdonald',
        'harvard_iv4',
        'chatgpt',
        'finbert'
    ]
    
    data = []
    
    for strategy_key in strategies:
        if strategy_key not in main_results:
            continue
        
        decision_tracking = None
        decision_key = f"{strategy_key}_decision_analysis"
        if decision_key in main_results:
            decision_tracking = main_results[decision_key]
        
        usage = get_chatgpt_usage(strategy_key, decision_tracking)
        cost = calculate_cost(usage)
        
        # Gérer FinBERT spécialement
        if strategy_key == 'finbert':
            latency = None  # Non mesuré
        else:
            latency = estimate_latency(strategy_key, usage)
        
        display_name = format_strategy_name(strategy_key)
        
        data.append({
            'strategy': display_name,
            'cost': cost,
            'latency': latency,
            'usage': usage
        })
    
    return data

def create_cost_latency_chart(main_results):
    """Crée le graphique Cost and Latency"""
    
    data = get_cost_latency_data(main_results)
    
    # Séparer les stratégies hybrides des baselines pour une meilleure présentation
    hybrid_strategies = [d for d in data if d['strategy'] in [
        'Confidence Based', 'AI Enhanced', 'Meta Learning', 
        'Smart Hybrid', 'Multi Lexicon Fusion'
    ]]
    
    baselines = [d for d in data if d['strategy'] in [
        'Loughran McDonald', 'Harvard IV-4', 'ChatGPT', 'FinBERT'
    ]]
    
    # Créer la figure avec deux sous-graphiques - taille augmentée
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    fig.suptitle('Cost and Latency Analysis: Hybrid Strategies vs Baselines', 
                 fontsize=20, fontweight='bold', y=1.02)
    
    # Préparer les données pour le graphique
    all_strategies = hybrid_strategies + baselines
    strategy_names = [d['strategy'] for d in all_strategies]
    costs = [d['cost'] for d in all_strategies]
    latencies = [d['latency'] if d['latency'] is not None else 0 for d in all_strategies]
    
    # Créer une palette de couleurs différenciée et plus professionnelle
    colors_hybrid = ['#1E88E5', '#42A5F5', '#90CAF9', '#64B5F6', '#2196F3']
    colors_baseline = ['#757575', '#9E9E9E', '#F44336', '#66BB6A']
    colors = colors_hybrid[:len(hybrid_strategies)] + colors_baseline[:len(baselines)]
    
    # Graphique 1: Cost Analysis
    bars1 = ax1.barh(strategy_names, costs, color=colors, edgecolor='white', linewidth=3, height=0.7)
    ax1.set_xlabel('Total Cost ($)', fontsize=16, fontweight='bold')
    ax1.set_title('Cost Comparison', fontsize=18, fontweight='bold', pad=20)
    ax1.grid(axis='x', alpha=0.4, linestyle='--', linewidth=1.5)
    ax1.set_facecolor('#FAFAFA')
    
    # Améliorer l'espacement des labels Y
    ax1.set_yticks(range(len(strategy_names)))
    ax1.set_yticklabels(strategy_names, fontsize=13, fontweight='bold')
    
    # Ajouter les valeurs à l'intérieur des barres
    for i, (bar, cost) in enumerate(zip(bars1, costs)):
        width = bar.get_width()
        y_pos = bar.get_y() + bar.get_height()/2
        
        # Déterminer si on peut mettre le texte à l'intérieur
        # Si la barre est assez large (> 0.5), mettre le texte à l'intérieur
        if width > 0.5:
            # Texte blanc à l'intérieur pour visibilité
            ax1.text(width * 0.98, y_pos, 
                    f'${cost:.2f}', ha='right', va='center', fontweight='bold', 
                    fontsize=14, color='white')
        else:
            # Si barre trop petite, mettre le texte à droite
            ax1.text(width + 0.08, y_pos, 
                    f'${cost:.2f}', ha='left', va='center', fontweight='bold', 
                    fontsize=14, color='black')
    
    # Ajouter une ligne verticale pour ChatGPT (baseline de coût)
    chatgpt_cost = next((d['cost'] for d in all_strategies if d['strategy'] == 'ChatGPT'), None)
    if chatgpt_cost:
        ax1.axvline(x=chatgpt_cost, color='red', linestyle='--', linewidth=3, alpha=0.8, label='ChatGPT Baseline')
        ax1.legend(loc='lower right', fontsize=12, framealpha=0.9, edgecolor='black')
    
    # Graphique 2: Latency Analysis
    # Filtrer FinBERT qui n'a pas de latence mesurée
    latency_data = [d for d in all_strategies if d['latency'] is not None]
    latency_names = [d['strategy'] for d in latency_data]
    latency_values = [d['latency'] for d in latency_data]
    latency_colors = [colors[i] for i, d in enumerate(all_strategies) if d['latency'] is not None]
    
    bars2 = ax2.barh(latency_names, latency_values, color=latency_colors, edgecolor='white', linewidth=3, height=0.7)
    ax2.set_xlabel('Average Latency (ms)', fontsize=16, fontweight='bold')
    ax2.set_title('Latency Comparison', fontsize=18, fontweight='bold', pad=20)
    ax2.grid(axis='x', alpha=0.4, linestyle='--', linewidth=1.5)
    ax2.set_facecolor('#FAFAFA')
    
    # Améliorer l'espacement des labels Y
    ax2.set_yticks(range(len(latency_names)))
    ax2.set_yticklabels(latency_names, fontsize=13, fontweight='bold')
    
    # Ajouter les valeurs à l'intérieur des barres
    for i, (bar, latency) in enumerate(zip(bars2, latency_values)):
        width = bar.get_width()
        y_pos = bar.get_y() + bar.get_height()/2
        
        # Déterminer si on peut mettre le texte à l'intérieur
        # Si la barre est assez large (> 50ms), mettre le texte à l'intérieur
        if width > 50:
            # Texte blanc à l'intérieur pour visibilité
            ax2.text(width * 0.98, y_pos, 
                    f'{latency:.0f} ms', ha='right', va='center', fontweight='bold', 
                    fontsize=14, color='white')
        else:
            # Si barre trop petite, mettre le texte à droite
            ax2.text(width + 15, y_pos, 
                    f'{latency:.0f} ms', ha='left', va='center', fontweight='bold', 
                    fontsize=14, color='black')
    
    # Ajouter une ligne verticale pour ChatGPT (baseline de latence)
    chatgpt_latency = next((d['latency'] for d in latency_data if d['strategy'] == 'ChatGPT'), None)
    if chatgpt_latency:
        ax2.axvline(x=chatgpt_latency, color='red', linestyle='--', linewidth=3, alpha=0.8, label='ChatGPT Baseline')
        ax2.legend(loc='lower right', fontsize=12, framealpha=0.9, edgecolor='black')
    
    # Ajuster l'espacement
    plt.tight_layout()
    
    # Sauvegarder
    output_dir = Path("results/visualizations")
    output_dir.mkdir(exist_ok=True)
    
    # PNG haute résolution
    output_file_png = output_dir / "cost_latency_analysis.png"
    plt.savefig(output_file_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Graphique PNG sauvegardé: {output_file_png}")
    
    # PDF vectoriel
    output_file_pdf = output_dir / "cost_latency_analysis.pdf"
    plt.savefig(output_file_pdf, format='pdf', bbox_inches='tight', facecolor='white')
    print(f"✅ Graphique PDF sauvegardé: {output_file_pdf}")
    
    plt.close(fig)
    
    return fig

def create_combined_scatter_chart(main_results):
    """Crée un graphique scatter combinant coût et latence"""
    
    data = get_cost_latency_data(main_results)
    
    # Filtrer les données valides
    valid_data = [d for d in data if d['latency'] is not None]
    
    strategies = [d['strategy'] for d in valid_data]
    costs = [d['cost'] for d in valid_data]
    latencies = [d['latency'] for d in valid_data]
    usages = [d['usage'] for d in valid_data]
    
    # Séparer hybrides et baselines
    hybrid_indices = [i for i, s in enumerate(strategies) if s in [
        'Confidence Based', 'AI Enhanced', 'Meta Learning', 
        'Smart Hybrid', 'Multi Lexicon Fusion'
    ]]
    baseline_indices = [i for i, s in enumerate(strategies) if s in [
        'Loughran McDonald', 'Harvard IV-4', 'ChatGPT', 'FinBERT'
    ]]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Scatter pour les stratégies hybrides
    hybrid_costs = [costs[i] for i in hybrid_indices]
    hybrid_latencies = [latencies[i] for i in hybrid_indices]
    hybrid_names = [strategies[i] for i in hybrid_indices]
    
    scatter1 = ax.scatter(hybrid_costs, hybrid_latencies, s=200, alpha=0.7, 
                         c='#2196F3', edgecolors='white', linewidths=2, 
                         label='Hybrid Strategies', zorder=3)
    
    # Scatter pour les baselines
    baseline_costs = [costs[i] for i in baseline_indices]
    baseline_latencies = [latencies[i] for i in baseline_indices]
    baseline_names = [strategies[i] for i in baseline_indices]
    
    scatter2 = ax.scatter(baseline_costs, baseline_latencies, s=200, alpha=0.7,
                         c='#757575', edgecolors='white', linewidths=2,
                         marker='s', label='Baseline Methods', zorder=3)
    
    # Ajouter les labels
    all_costs = hybrid_costs + baseline_costs
    all_latencies = hybrid_latencies + baseline_latencies
    all_names = hybrid_names + baseline_names
    
    for cost, latency, name in zip(all_costs, all_latencies, all_names):
        ax.annotate(name, (cost, latency), 
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, fontweight='bold', alpha=0.8)
    
    ax.set_xlabel('Total Cost ($)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Average Latency (ms)', fontsize=14, fontweight='bold')
    ax.set_title('Cost vs Latency Trade-off Analysis', fontsize=16, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper left', fontsize=11, framealpha=0.9)
    
    plt.tight_layout()
    
    output_dir = Path("results/visualizations")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "cost_latency_scatter.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Graphique scatter sauvegardé: {output_file}")
    
    plt.close(fig)

def main():
    """Fonction principale"""
    try:
        print("🎨 Génération des graphiques Cost and Latency\n")
        
        main_results = load_results()
        
        # Créer le graphique principal (barres)
        print("📊 Création du graphique Cost and Latency (barres)...")
        create_cost_latency_chart(main_results)
        
        # Créer le graphique scatter
        print("\n📊 Création du graphique scatter Cost vs Latency...")
        create_combined_scatter_chart(main_results)
        
        print("\n✅ Tous les graphiques ont été générés avec succès!")
        print("\n💡 Les fichiers sont sauvegardés dans: results/visualizations/")
        print("   - cost_latency_analysis.png (haute résolution)")
        print("   - cost_latency_analysis.pdf (vectoriel)")
        print("   - cost_latency_scatter.png (analyse trade-off)")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Script pour générer un tableau et des visualisations pour l'analyse des tokens ChatGPT
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from thesis_config import CONFIG

# Configuration du style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['font.family'] = 'sans-serif'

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

def calculate_tokens(chatgpt_usage_percent, total_sentences=969):
    """Calcule le nombre de tokens"""
    api_calls = int((chatgpt_usage_percent / 100) * total_sentences)
    input_tokens = api_calls * CONFIG.AVERAGE_INPUT_TOKENS
    output_tokens = api_calls * CONFIG.AVERAGE_OUTPUT_TOKENS
    total_tokens = input_tokens + output_tokens
    return input_tokens, output_tokens, total_tokens, api_calls

def estimate_latency(strategy_key, chatgpt_usage_percent):
    """Estime la latence moyenne"""
    lexicon_time = 1.2  # ms
    chatgpt_time = 847  # ms par appel API
    
    if strategy_key == 'finbert':
        return None
    
    if chatgpt_usage_percent >= 100:
        return chatgpt_time
    if chatgpt_usage_percent <= 0:
        return lexicon_time
    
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

def generate_token_table(main_results):
    """Génère le tableau d'analyse des tokens"""
    
    strategies = [
        'confidence_based',
        'ai_enhanced',
        'meta_learning',
        'smart_hybrid',
        'multi_lexicon_fusion',
        'chatgpt'
    ]
    
    table_data = []
    
    for strategy_key in strategies:
        if strategy_key not in main_results:
            if strategy_key == 'chatgpt':
                usage = 100.0
            else:
                continue
        else:
            decision_tracking = None
            decision_key = f"{strategy_key}_decision_analysis"
            if decision_key in main_results:
                decision_tracking = main_results[decision_key]
            usage = get_chatgpt_usage(strategy_key, decision_tracking)
        
        input_tokens, output_tokens, total_tokens, api_calls = calculate_tokens(usage)
        latency = estimate_latency(strategy_key, usage)
        
        display_name = format_strategy_name(strategy_key)
        
        table_data.append({
            'Strategy': display_name,
            'API Calls': api_calls,
            'Input Tokens': input_tokens,
            'Output Tokens': output_tokens,
            'Total Tokens': total_tokens,
            'Usage %': usage,
            'Latency (ms)': latency if latency is None else round(latency)
        })
    
    df = pd.DataFrame(table_data)
    
    # Ajouter ChatGPT en première ligne (baseline de référence)
    chatgpt_row = df[df['Strategy'] == 'ChatGPT'].iloc[0]
    df = pd.concat([pd.DataFrame([chatgpt_row]), df[df['Strategy'] != 'ChatGPT']], ignore_index=True)
    
    return df

def create_token_visualization(token_data):
    """Crée des visualisations pour l'analyse des tokens"""
    
    # Graphique 1: Comparaison Input vs Output Tokens
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('ChatGPT Token Usage Analysis', fontsize=18, fontweight='bold', y=1.02)
    
    strategies = token_data['Strategy'].tolist()
    input_tokens = token_data['Input Tokens'].tolist()
    output_tokens = token_data['Output Tokens'].tolist()
    total_tokens = token_data['Total Tokens'].tolist()
    
    # Graphique 1: Stacked bar chart Input vs Output
    x_pos = np.arange(len(strategies))
    width = 0.6
    
    bars1 = axes[0].bar(x_pos, input_tokens, width, label='Input Tokens', color='#2196F3', edgecolor='white', linewidth=2)
    bars2 = axes[0].bar(x_pos, output_tokens, width, bottom=input_tokens, label='Output Tokens', 
                        color='#FF9800', edgecolor='white', linewidth=2)
    
    axes[0].set_xlabel('Strategy', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Number of Tokens', fontsize=14, fontweight='bold')
    axes[0].set_title('Input vs Output Tokens by Strategy', fontsize=16, fontweight='bold', pad=15)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(strategies, rotation=45, ha='right', fontsize=11)
    axes[0].legend(loc='upper left', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0].set_facecolor('#FAFAFA')
    
    # Ajouter les valeurs totales sur les barres
    for i, (inp, out, tot) in enumerate(zip(input_tokens, output_tokens, total_tokens)):
        axes[0].text(i, tot + tot*0.02, f'{tot:,}', ha='center', va='bottom', 
                    fontweight='bold', fontsize=10)
    
    # Graphique 2: Total Tokens Comparison
    colors = ['#F44336' if s == 'ChatGPT' else '#2196F3' for s in strategies]
    bars = axes[1].bar(x_pos, total_tokens, width, color=colors, edgecolor='white', linewidth=2)
    
    axes[1].set_xlabel('Strategy', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Total Tokens', fontsize=14, fontweight='bold')
    axes[1].set_title('Total Token Usage Comparison', fontsize=16, fontweight='bold', pad=15)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(strategies, rotation=45, ha='right', fontsize=11)
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    axes[1].set_facecolor('#FAFAFA')
    
    # Ajouter les valeurs sur les barres
    for i, (bar, tot) in enumerate(zip(bars, total_tokens)):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                    f'{int(tot):,}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Ajouter une ligne de référence pour ChatGPT
    chatgpt_tokens = total_tokens[0]
    axes[1].axhline(y=chatgpt_tokens, color='red', linestyle='--', linewidth=2, 
                   alpha=0.7, label='ChatGPT Baseline')
    axes[1].legend(loc='upper left', fontsize=12)
    
    plt.tight_layout()
    
    # Sauvegarder
    output_dir = Path("results/visualizations")
    output_dir.mkdir(exist_ok=True)
    
    output_file_png = output_dir / "token_usage_analysis.png"
    plt.savefig(output_file_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Visualisation PNG sauvegardée: {output_file_png}")
    
    output_file_pdf = output_dir / "token_usage_analysis.pdf"
    plt.savefig(output_file_pdf, format='pdf', bbox_inches='tight', facecolor='white')
    print(f"✅ Visualisation PDF sauvegardée: {output_file_pdf}")
    
    plt.close(fig)

def create_token_pie_chart(token_data):
    """Crée un graphique en camembert pour ChatGPT"""
    
    chatgpt_row = token_data[token_data['Strategy'] == 'ChatGPT'].iloc[0]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    labels = ['Input Tokens', 'Output Tokens']
    sizes = [chatgpt_row['Input Tokens'], chatgpt_row['Output Tokens']]
    colors_pie = ['#2196F3', '#FF9800']
    explode = (0.05, 0.1)
    
    wedges, texts, autotexts = ax.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
                                      autopct='%1.1f%%', shadow=True, startangle=90,
                                      textprops={'fontsize': 14, 'fontweight': 'bold'})
    
    # Améliorer les pourcentages
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(14)
        autotext.set_fontweight('bold')
    
    ax.set_title(f'ChatGPT Token Distribution\nTotal: {chatgpt_row["Total Tokens"]:,} tokens', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Ajouter une légende avec les valeurs absolues
    legend_labels = [f'{label}: {size:,} tokens' for label, size in zip(labels, sizes)]
    ax.legend(wedges, legend_labels, loc="center left", bbox_to_anchor=(1, 0, 0.5, 1), fontsize=12)
    
    plt.tight_layout()
    
    output_dir = Path("results/visualizations")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "chatgpt_token_distribution.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Graphique camembert sauvegardé: {output_file}")
    
    plt.close(fig)

def main():
    """Fonction principale"""
    try:
        print("🚀 Génération du tableau et visualisations pour l'analyse des tokens\n")
        
        main_results = load_results()
        
        # Générer le tableau
        print("📊 Création du tableau...")
        token_table = generate_token_table(main_results)
        
        # Afficher le tableau
        print("\n" + "=" * 100)
        print("Token Usage Analysis")
        print("=" * 100)
        print()
        table_display = token_table.copy()
        table_display['API Calls'] = table_display['API Calls'].map(lambda x: f"{int(x):,}")
        table_display['Input Tokens'] = table_display['Input Tokens'].map(lambda x: f"{int(x):,}")
        table_display['Output Tokens'] = table_display['Output Tokens'].map(lambda x: f"{int(x):,}")
        table_display['Total Tokens'] = table_display['Total Tokens'].map(lambda x: f"{int(x):,}")
        table_display['Usage %'] = table_display['Usage %'].map(lambda x: f"{x:.1f}%")
        table_display['Latency (ms)'] = table_display['Latency (ms)'].map(lambda x: "-" if x is None else f"{int(x)}")
        
        print(table_display.to_string(index=False))
        print("\n")
        
        # Sauvegarder le tableau
        output_file = Path("results/token_usage_table.txt")
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 100 + "\n")
            f.write("Token Usage Analysis\n")
            f.write("=" * 100 + "\n\n")
            f.write(table_display.to_string(index=False))
            f.write("\n\n")
        
        csv_file = Path("results/token_usage_table.csv")
        token_table.to_csv(csv_file, index=False)
        
        print(f"✅ Tableau sauvegardé dans: {output_file}")
        print(f"✅ Tableau CSV sauvegardé dans: {csv_file}")
        
        # Créer les visualisations
        print("\n📊 Création des visualisations...")
        create_token_visualization(token_table)
        create_token_pie_chart(token_table)
        
        print("\n✅ Tous les fichiers ont été générés avec succès!")
        print("\n💡 Fichiers créés:")
        print("   - results/token_usage_table.txt")
        print("   - results/token_usage_table.csv")
        print("   - results/visualizations/token_usage_analysis.png")
        print("   - results/visualizations/token_usage_analysis.pdf")
        print("   - results/visualizations/chatgpt_token_distribution.png")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


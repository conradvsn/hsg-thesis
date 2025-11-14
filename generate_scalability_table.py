#!/usr/bin/env python3
"""
Script pour calculer le coût par texte et les économies vs ChatGPT
pour un volume de 1 million de textes financiers par mois.
"""

import json
import re
import pandas as pd
from pathlib import Path
from thesis_config import CONFIG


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
        return CONFIG.META_LEARNING_API_USAGE_PERCENT

    if strategy_key == 'multi_lexicon_fusion':
        return CONFIG.MULTI_LEXICON_API_USAGE_PERCENT

    if decision_tracking and 'decision_distribution' in decision_tracking:
        method_percentages = decision_tracking['decision_distribution']
        total_api_calls = 0

        for method, percentage in method_percentages.items():
            sample_count = int(total_samples * percentage / 100)
            method_lower = method.lower()

            if 'confidence single' in method_lower and 'chatgpt' in method_lower:
                total_api_calls += sample_count
            elif 'confidence hybrid' in method_lower and 'chatgpt' in method_lower:
                total_api_calls += int(sample_count * CONFIG.HYBRID_API_USAGE_RATIO)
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


def generate_scalability_table(main_results, monthly_volume=1_000_000):
    """Génère le tableau de coûts pour un volume mensuel donné"""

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

    cost_per_sample_chatgpt = CONFIG.calculate_total_cost_per_sample()
    monthly_cost_chatgpt = cost_per_sample_chatgpt * monthly_volume

    table_data = []

    for strategy_key in strategies:
        if strategy_key not in main_results:
            decision_tracking = None
        else:
            decision_key = f"{strategy_key}_decision_analysis"
            decision_tracking = main_results.get(decision_key)

        usage = get_chatgpt_usage(strategy_key, decision_tracking, CONFIG.TOTAL_SAMPLES)

        cost_per_text = (usage / 100) * cost_per_sample_chatgpt
        monthly_cost = cost_per_text * monthly_volume
        savings_per_text = cost_per_sample_chatgpt - cost_per_text
        monthly_savings = savings_per_text * monthly_volume
        savings_percent = (savings_per_text / cost_per_sample_chatgpt * 100) if cost_per_sample_chatgpt else 0

        display_name = format_strategy_name(strategy_key)

        table_data.append({
            'Strategy': display_name,
            'LLM Usage (%)': usage,
            'Cost per Text ($)': cost_per_text,
            'Monthly Cost ($)': monthly_cost,
            'Savings per Text ($)': savings_per_text,
            'Monthly Savings ($)': monthly_savings,
            'Savings (%)': savings_percent
        })

    df = pd.DataFrame(table_data)

    # Assurer que ChatGPT est la première ligne (baseline)
    df = df.sort_values(by='Strategy')
    chatgpt_row = df[df['Strategy'] == 'ChatGPT']
    df = pd.concat([chatgpt_row, df[df['Strategy'] != 'ChatGPT']], ignore_index=True)

    return df


def main():
    try:
        print("🚀 Génération du tableau de coûts pour 1M textes/mois\n")

        main_results = load_results()
        scalability_table = generate_scalability_table(main_results)

        # Préparer l'affichage
        display_table = scalability_table.copy()
        display_table['LLM Usage (%)'] = display_table['LLM Usage (%)'].map(lambda x: f"{x:.1f}%")
        display_table['Cost per Text ($)'] = display_table['Cost per Text ($)'].map(lambda x: f"${x:.4f}")
        display_table['Monthly Cost ($)'] = display_table['Monthly Cost ($)'].map(lambda x: f"${x:,.2f}")
        display_table['Savings per Text ($)'] = display_table['Savings per Text ($)'].map(lambda x: f"${x:.4f}")
        display_table['Monthly Savings ($)'] = display_table['Monthly Savings ($)'].map(lambda x: f"${x:,.2f}")
        display_table['Savings (%)'] = display_table['Savings (%)'].map(lambda x: f"{x:.1f}%")

        print("=" * 120)
        print("Cost per Text and Monthly Savings vs ChatGPT (1M texts/month)")
        print("=" * 120)
        print()
        print(display_table.to_string(index=False))
        print()

        # Sauvegarder les fichiers
        output_file = Path("results/scalability_cost_table.txt")
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 120 + "\n")
            f.write("Cost per Text and Monthly Savings vs ChatGPT (1M texts/month)\n")
            f.write("=" * 120 + "\n\n")
            f.write(display_table.to_string(index=False))
            f.write("\n\n")

        csv_file = Path("results/scalability_cost_table.csv")
        scalability_table.to_csv(csv_file, index=False)

        print(f"✅ Tableau sauvegardé dans: {output_file}")
        print(f"✅ Tableau CSV sauvegardé dans: {csv_file}")

    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


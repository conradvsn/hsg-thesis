#!/usr/bin/env python3
"""
Script pour calculer le nombre total de tokens utilisés par ChatGPT
pour l'analyse complète sans cache
"""

from thesis_config import CONFIG

def calculate_chatgpt_tokens():
    """Calcule les tokens ChatGPT pour l'analyse complète"""
    
    # Paramètres de configuration
    total_samples = CONFIG.TOTAL_SAMPLES
    avg_input_tokens = CONFIG.AVERAGE_INPUT_TOKENS
    avg_output_tokens = CONFIG.AVERAGE_OUTPUT_TOKENS
    input_cost_per_1k = CONFIG.INPUT_COST_PER_1K_TOKENS
    output_cost_per_1k = CONFIG.OUTPUT_COST_PER_1K_TOKENS
    
    # ChatGPT utilise 100% d'appels API (pas de cache, pas de stratégie hybride)
    chatgpt_api_calls = total_samples
    
    # Calcul des tokens
    total_input_tokens = chatgpt_api_calls * avg_input_tokens
    total_output_tokens = chatgpt_api_calls * avg_output_tokens
    total_tokens = total_input_tokens + total_output_tokens
    
    # Calcul des coûts
    input_cost = (total_input_tokens * input_cost_per_1k) / 1000
    output_cost = (total_output_tokens * output_cost_per_1k) / 1000
    total_cost = input_cost + output_cost
    
    print("=" * 80)
    print("ChatGPT Token Usage Analysis (Complete Analysis Without Cache)")
    print("=" * 80)
    print()
    print(f"Dataset Size: {total_samples} samples")
    print(f"ChatGPT API Calls: {chatgpt_api_calls} (100% usage)")
    print()
    print("Token Usage:")
    print(f"  Average Input Tokens per Sample: {avg_input_tokens}")
    print(f"  Average Output Tokens per Sample: {avg_output_tokens}")
    print()
    print(f"  Total Input Tokens:  {total_input_tokens:,}")
    print(f"  Total Output Tokens: {total_output_tokens:,}")
    print(f"  Total Tokens:        {total_tokens:,}")
    print()
    print("Cost Analysis:")
    print(f"  Input Cost ($0.03 per 1K tokens):  ${input_cost:.4f}")
    print(f"  Output Cost ($0.06 per 1K tokens): ${output_cost:.4f}")
    print(f"  Total Cost:                         ${total_cost:.2f}")
    print()
    print("=" * 80)
    
    return {
        'total_samples': total_samples,
        'api_calls': chatgpt_api_calls,
        'input_tokens': total_input_tokens,
        'output_tokens': total_output_tokens,
        'total_tokens': total_tokens,
        'input_cost': input_cost,
        'output_cost': output_cost,
        'total_cost': total_cost
    }

if __name__ == "__main__":
    calculate_chatgpt_tokens()


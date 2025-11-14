#!/usr/bin/env python3
"""
Script pour générer le tableau "Confidence-Based Trigger Analysis"
"""

import json
import pandas as pd
from pathlib import Path

def load_results():
    """Charge les fichiers de résultats JSON"""
    results_dir = Path("results")
    
    main_results_file = results_dir / "hybrid_analyses_optimized.json"
    
    if not main_results_file.exists():
        raise FileNotFoundError(f"{main_results_file} n'existe pas")
    
    with open(main_results_file, 'r') as f:
        main_results = json.load(f)
    
    return main_results

def generate_confidence_trigger_table(main_results):
    """Génère le tableau Confidence-Based Trigger Analysis"""
    
    if 'confidence_based' not in main_results:
        raise ValueError("Données confidence_based non trouvées")
    
    # Accéder aux données decision_tracking
    confidence_data = main_results['confidence_based']
    
    if 'decision_tracking' not in confidence_data:
        raise ValueError("decision_tracking non trouvé dans confidence_based")
    
    decision_tracking = confidence_data['decision_tracking']
    
    # Extraire les données
    method_distribution = decision_tracking.get('method_distribution', {})
    method_percentages = decision_tracking.get('method_percentages', {})
    method_accuracies = decision_tracking.get('method_accuracies', {})
    total_decisions = decision_tracking.get('total_decisions', 969)
    
    table_data = []
    
    # Mapper les noms des méthodes pour l'affichage
    method_name_map = {
        'Confidence Single (Chatgpt)': 'Confidence Single (ChatGPT)',
        'Confidence Hybrid (Chatgpt+Loughran_Mcdonald)': 'Confidence Hybrid (ChatGPT+Loughran_Mcdonald)',
        'Confidence Hybrid (Chatgpt+Harvard)': 'Confidence Hybrid (ChatGPT+Harvard)'
    }
    
    # Trier les méthodes dans l'ordre souhaité
    method_order = [
        'Confidence Single (Chatgpt)',
        'Confidence Hybrid (Chatgpt+Loughran_Mcdonald)',
        'Confidence Hybrid (Chatgpt+Harvard)'
    ]
    
    for method_key in method_order:
        if method_key not in method_distribution:
            continue
        
        count = method_distribution[method_key]
        percentage = method_percentages.get(method_key, 0.0)
        accuracy = method_accuracies.get(method_key, 0.0) * 100
        
        # Déterminer l'usage LLM
        method_lower = method_key.lower()
        if 'single' in method_lower and 'chatgpt' in method_lower:
            llm_usage = "100%"
        elif 'hybrid' in method_lower:
            llm_usage = "~50%"
        else:
            llm_usage = "Variable"
        
        # Formater le nom pour l'affichage
        display_name = method_name_map.get(method_key, method_key)
        
        table_data.append([
            display_name,
            count,
            f"{percentage:.1f}%",
            f"{accuracy:.1f}%",
            llm_usage
        ])
    
    # Ajouter la ligne de total
    table_data.append([
        "**Total Dataset**",
        total_decisions,
        "100.0%",
        "-",
        "~75%"
    ])
    
    df = pd.DataFrame(table_data, columns=[
        'Trigger Condition',
        'Number of Sentences',
        'Percentage',
        'Accuracy',
        'LLM Usage'
    ])
    
    return df

def main():
    """Fonction principale"""
    try:
        print("🚀 Génération du tableau Confidence-Based Trigger Analysis\n")
        
        main_results = load_results()
        
        # Générer le tableau
        table = generate_confidence_trigger_table(main_results)
        
        # Afficher
        print("=" * 80)
        print("Confidence-Based Trigger Analysis")
        print("=" * 80)
        print()
        print(table.to_string(index=False))
        print("\n")
        
        # Sauvegarder dans un fichier
        output_file = Path("results/confidence_trigger_analysis.txt")
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("Confidence-Based Trigger Analysis\n")
            f.write("=" * 80 + "\n")
            f.write("\n")
            f.write(table.to_string(index=False))
            f.write("\n\n")
        
        # Sauvegarder aussi en CSV
        csv_file = Path("results/confidence_trigger_analysis.csv")
        table.to_csv(csv_file, index=False)
        
        print(f"✅ Tableau sauvegardé dans: {output_file}")
        print(f"✅ Tableau CSV sauvegardé dans: {csv_file}")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


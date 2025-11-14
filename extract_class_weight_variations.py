#!/usr/bin/env python3
"""
Extracteur des variations de pondération de classes pour tous les analyseurs.
Analyse le fichier new_advanced_extensions.json pour extraire les résultats de pondération
et présenter la méthodologie employée.
"""

import json
import pandas as pd
from pathlib import Path

def load_results():
    """Charge les résultats depuis le fichier JSON."""
    results_path = Path("results/new_advanced_extensions.json")
    with open(results_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_methodology():
    """Extrait la méthodologie des variations de pondération."""
    methodology = {
        "titre": "Méthodologie des Variations de Pondération de Classes",
        "description": """
        Cette analyse teste différentes stratégies de pondération des classes pour chaque analyseur
        afin d'optimiser les performances sur des données déséquilibrées.
        """,
        "strategies_testees": {
            "uniform": {
                "description": "Pondération uniforme (1.0 pour toutes les classes)",
                "formule": "neutral=1.0, positive=1.0, negative=1.0"
            },
            "balanced": {
                "description": "Pondération équilibrée inversement proportionnelle aux fréquences",
                "formule": "w_i = n_samples / (n_classes * n_samples_i)"
            },
            "inverse_frequency": {
                "description": "Pondération inversement proportionnelle aux fréquences",
                "formule": "w_i = 1 / freq_i"
            },
            "minority_focused": {
                "description": "Pondération focalisée sur les classes minoritaires",
                "formule": "Amplification des classes sous-représentées"
            },
            "sentiment_focused": {
                "description": "Pondération axée sur les sentiments positifs/négatifs",
                "formule": "Réduction du poids de la classe neutre"
            },
            "custom_financial": {
                "description": "Pondération personnalisée pour le contexte financier",
                "formule": "Optimisation spécifique au domaine financier"
            }
        },
        "strategies_binaires": {
            "binary_vs_neutral": {
                "description": "Classification binaire: sentiment vs neutre",
                "approche": "Regroupe positive+negative vs neutral"
            },
            "sentiment_strength": {
                "description": "Classification binaire: positive vs negative",
                "approche": "Exclut la classe neutre, focus sur polarité"
            },
            "financial_relevance": {
                "description": "Classification binaire basée sur la pertinence financière",
                "approche": "Pertinent vs non-pertinent financièrement"
            }
        },
        "metriques_evaluation": [
            "F1-Score macro (principale métrique)",
            "Précision par classe",
            "Rappel par classe",
            "Exactitude globale"
        ],
        "processus": [
            "1. Test de 6 stratégies de pondération par analyseur",
            "2. Évaluation sur échantillon test de 100 instances",
            "3. Calcul des métriques de performance",
            "4. Sélection de la meilleure stratégie par F1-Score",
            "5. Test supplémentaire de stratégies binaires",
            "6. Analyse de l'impact de la suppression de classe neutre"
        ]
    }
    return methodology

def extract_weight_variations(data):
    """Extrait les variations de pondération pour tous les analyseurs."""
    
    weight_variations = data.get("weight_variations", {}).get("individual_results", {})
    
    results = {}
    
    analyzers = [
        "loughran_mcdonald",
        "harvard_iv4", 
        "finbert",
        "chatgpt",
        "hybrid_confidence_based",
        "hybrid_ai_enhanced", 
        "hybrid_meta_learning",
        "hybrid_smart_hybrid"
    ]
    
    for analyzer in analyzers:
        if analyzer in weight_variations:
            analyzer_data = weight_variations[analyzer]
            class_weight_results = analyzer_data.get("class_weight_results", {})
            
            # Initialisation des variables
            weight_summary = {}
            binary_summary = {}
            neutral_impact = {}
            
            # Extraction des résultats de pondération depuis comparative_analysis
            # La structure est: analyzer_data -> comparative_analysis (pas dans class_weight_results)
            if "comparative_analysis" in analyzer_data:
                comp_analysis = analyzer_data["comparative_analysis"]
                
                if "best_weight_strategy" in comp_analysis:
                    weight_comp = comp_analysis["best_weight_strategy"]
                    weight_summary = {
                        "meilleure_strategie": weight_comp.get("best_strategy", "N/A"),
                        "meilleur_score": round(weight_comp.get("best_score", 0), 4),
                        "tous_les_scores": weight_comp.get("all_scores", {}),
                        "classement": weight_comp.get("improvement_ranking", [])
                    }
                
                # Extraction des résultats binaires
                if "binary_strategy_comparison" in comp_analysis:
                    binary_comp = comp_analysis["binary_strategy_comparison"]
                    binary_summary = {
                        "meilleure_strategie_binaire": binary_comp.get("best_strategy", "N/A"),
                        "meilleur_score_binaire": round(binary_comp.get("best_score", 0), 4),
                        "scores_strategies": binary_comp.get("strategy_scores", {})
                    }
                
                # Impact suppression classe neutre
                if "no_neutral_impact" in comp_analysis:
                    neutral_data = comp_analysis["no_neutral_impact"]
                    if analyzer in neutral_data.get("analyzer_impacts", {}):
                        impact = neutral_data["analyzer_impacts"][analyzer]
                        neutral_impact = {
                            "f1_score_binaire": round(impact.get("binary_f1_score", 0), 4),
                            "reduction_donnees": round(impact.get("data_reduction", 0), 2),
                            "score_compromis": round(impact.get("trade_off_score", 0), 4)
                        }
                    neutral_impact["recommandation"] = neutral_data.get("recommendation", "N/A")
            
            results[analyzer] = {
                "ponderation": weight_summary,
                "binaire": binary_summary,
                "impact_neutre": neutral_impact
            }
    
    return results

def create_summary_table(results):
    """Crée un tableau de résumé des variations de pondération."""
    
    summary_data = []
    
    for analyzer, data in results.items():
        ponderation = data.get("ponderation", {})
        binaire = data.get("binaire", {})
        neutral = data.get("impact_neutre", {})
        
        row = {
            "Analyseur": analyzer.replace("_", " ").title(),
            "Meilleure_Pondération": ponderation.get("meilleure_strategie", "N/A"),
            "Score_F1_Pondération": ponderation.get("meilleur_score", 0),
            "Meilleure_Stratégie_Binaire": binaire.get("meilleure_strategie_binaire", "N/A"),
            "Score_F1_Binaire": binaire.get("meilleur_score_binaire", 0),
            "F1_Sans_Neutre": neutral.get("f1_score_binaire", 0),
            "Réduction_Données": f"{neutral.get('reduction_donnees', 0)}%" if neutral.get('reduction_donnees') else "N/A",
            "Recommandation_Neutre": neutral.get("recommandation", "N/A")
        }
        summary_data.append(row)
    
    return pd.DataFrame(summary_data)

def analyze_patterns(results):
    """Analyse les patterns dans les résultats de pondération."""
    
    patterns = {
        "strategies_dominantes": {},
        "performance_moyenne": {},
        "impact_suppression_neutre": {},
        "recommendations": []
    }
    
    # Analyse des stratégies dominantes
    strategy_counts = {}
    binary_strategy_counts = {}
    
    for analyzer, data in results.items():
        # Stratégies de pondération
        best_strategy = data.get("ponderation", {}).get("meilleure_strategie", "")
        if best_strategy:
            strategy_counts[best_strategy] = strategy_counts.get(best_strategy, 0) + 1
        
        # Stratégies binaires
        best_binary = data.get("binaire", {}).get("meilleure_strategie_binaire", "")
        if best_binary:
            binary_strategy_counts[best_binary] = binary_strategy_counts.get(best_binary, 0) + 1
    
    patterns["strategies_dominantes"] = {
        "ponderation": sorted(strategy_counts.items(), key=lambda x: x[1], reverse=True),
        "binaire": sorted(binary_strategy_counts.items(), key=lambda x: x[1], reverse=True)
    }
    
    # Performance moyenne
    scores = [data.get("ponderation", {}).get("meilleur_score", 0) for data in results.values()]
    binary_scores = [data.get("binaire", {}).get("meilleur_score_binaire", 0) for data in results.values()]
    
    patterns["performance_moyenne"] = {
        "ponderation": {
            "moyenne": round(sum(scores) / len(scores) if scores else 0, 4),
            "min": round(min(scores) if scores else 0, 4),
            "max": round(max(scores) if scores else 0, 4)
        },
        "binaire": {
            "moyenne": round(sum(binary_scores) / len(binary_scores) if binary_scores else 0, 4),
            "min": round(min(binary_scores) if binary_scores else 0, 4),
            "max": round(max(binary_scores) if binary_scores else 0, 4)
        }
    }
    
    return patterns

def main():
    """Fonction principale."""
    print("=== ANALYSE DES VARIATIONS DE PONDÉRATION ===\n")
    
    # Chargement des données
    data = load_results()
    print("✓ Données chargées depuis new_advanced_extensions.json")
    
    # Extraction de la méthodologie
    methodology = extract_methodology()
    print("\n=== MÉTHODOLOGIE EMPLOYÉE ===")
    print(methodology["description"])
    
    print("\n--- Stratégies de Pondération Testées ---")
    for strategy, details in methodology["strategies_testees"].items():
        print(f"• {strategy.upper()}: {details['description']}")
        print(f"  Formule: {details['formule']}")
    
    print("\n--- Stratégies Binaires Testées ---")
    for strategy, details in methodology["strategies_binaires"].items():
        print(f"• {strategy.upper()}: {details['description']}")
        print(f"  Approche: {details['approche']}")
    
    print(f"\n--- Processus d'Évaluation ---")
    for step in methodology["processus"]:
        print(f"  {step}")
    
    # Extraction des résultats
    results = extract_weight_variations(data)
    print(f"\n✓ Résultats extraits pour {len(results)} analyseurs")
    
    # Création du tableau de résumé
    summary_df = create_summary_table(results)
    print("\n=== TABLEAU DE RÉSUMÉ DES VARIATIONS DE PONDÉRATION ===")
    print(summary_df.to_string(index=False))
    
    # Analyse des patterns
    patterns = analyze_patterns(results)
    
    print("\n=== ANALYSE DES PATTERNS ===")
    print("\n--- Stratégies Dominantes ---")
    print("Pondération:")
    for strategy, count in patterns["strategies_dominantes"]["ponderation"]:
        print(f"  • {strategy}: {count} analyseurs")
    
    print("\nBinaire:")
    for strategy, count in patterns["strategies_dominantes"]["binaire"]:
        print(f"  • {strategy}: {count} analyseurs")
    
    print("\n--- Performance Moyenne ---")
    perf = patterns["performance_moyenne"]
    print(f"Pondération: μ={perf['ponderation']['moyenne']}, min={perf['ponderation']['min']}, max={perf['ponderation']['max']}")
    print(f"Binaire: μ={perf['binaire']['moyenne']}, min={perf['binaire']['min']}, max={perf['binaire']['max']}")
    
    # Sauvegarde des résultats détaillés
    with open("results/class_weight_variations_detailed.json", "w", encoding="utf-8") as f:
        json.dump({
            "methodology": methodology,
            "results": results,
            "patterns": patterns
        }, f, indent=2, ensure_ascii=False)
    
    # Sauvegarde du tableau CSV
    summary_df.to_csv("results/class_weight_variations_summary.csv", index=False)
    
    print("\n✓ Résultats sauvegardés:")
    print("  - results/class_weight_variations_detailed.json")
    print("  - results/class_weight_variations_summary.csv")
    
    print("\n=== RÉSULTATS DÉTAILLÉS PAR ANALYSEUR ===")
    for analyzer, data in results.items():
        print(f"\n--- {analyzer.upper().replace('_', ' ')} ---")
        
        ponderation = data.get("ponderation", {})
        if ponderation:
            print(f"Meilleure pondération: {ponderation.get('meilleure_strategie', 'N/A')}")
            print(f"Score F1: {ponderation.get('meilleur_score', 0)}")
            if ponderation.get('tous_les_scores'):
                print("Tous les scores:")
                for strategy, score in ponderation['tous_les_scores'].items():
                    print(f"  • {strategy}: {round(score, 4)}")
        
        binaire = data.get("binaire", {})
        if binaire:
            print(f"Meilleure stratégie binaire: {binaire.get('meilleure_strategie_binaire', 'N/A')}")
            print(f"Score F1 binaire: {binaire.get('meilleur_score_binaire', 0)}")
        
        neutral = data.get("impact_neutre", {})
        if neutral:
            print(f"Impact suppression neutre: F1={neutral.get('f1_score_binaire', 0)}, "
                  f"Réduction={neutral.get('reduction_donnees', 0)}%")
            print(f"Recommandation: {neutral.get('recommandation', 'N/A')}")

if __name__ == "__main__":
    main()
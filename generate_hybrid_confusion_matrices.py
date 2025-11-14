#!/usr/bin/env python3
"""
Script pour générer les matrices de confusion des 5 stratégies hybrides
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

def format_confusion_matrix(matrix, labels):
    """Formate une matrice de confusion en DataFrame"""
    df = pd.DataFrame(matrix, index=labels, columns=[f"Predicted {label}" for label in labels])
    return df

def generate_confusion_matrices(main_results):
    """Génère les matrices de confusion pour les 5 stratégies hybrides"""
    
    strategies = [
        'confidence_based',
        'ai_enhanced',
        'meta_learning',
        'smart_hybrid',
        'multi_lexicon_fusion'
    ]
    
    name_map = {
        'confidence_based': 'Confidence Based',
        'ai_enhanced': 'AI Enhanced',
        'meta_learning': 'Meta Learning',
        'smart_hybrid': 'Smart Hybrid',
        'multi_lexicon_fusion': 'Multi Lexicon Fusion'
    }
    
    matrices = {}
    
    for strategy_key in strategies:
        if strategy_key not in main_results:
            print(f"⚠️  Stratégie {strategy_key} non trouvée")
            continue
        
        data = main_results[strategy_key]
        
        if 'confusion_matrix' not in data:
            print(f"⚠️  Matrice de confusion non trouvée pour {strategy_key}")
            continue
        
        matrix = data['confusion_matrix']
        labels = data.get('confusion_matrix_labels', ['negative', 'neutral', 'positive'])
        
        # Vérifier que la matrice est bien formatée
        if len(matrix) != len(labels):
            print(f"⚠️  Dimensions incorrectes pour {strategy_key}")
            continue
        
        # Créer le DataFrame
        df = format_confusion_matrix(matrix, labels)
        
        # Calculer les totaux
        df['Total'] = df.sum(axis=1)
        df.loc['Total'] = df.sum(axis=0)
        
        matrices[name_map[strategy_key]] = {
            'matrix': matrix,
            'labels': labels,
            'dataframe': df,
            'accuracy': data.get('accuracy', 0.0),
            'correct_predictions': int(sum(matrix[i][i] for i in range(len(matrix)))),
            'total_samples': int(df.loc['Total', 'Total'])
        }
    
    return matrices

def print_confusion_matrix(name, matrix_info):
    """Affiche une matrice de confusion formatée"""
    print("=" * 80)
    print(f"CONFUSION MATRIX: {name}")
    print("=" * 80)
    print(f"Accuracy: {matrix_info['accuracy']:.4f} ({matrix_info['accuracy']*100:.1f}%)")
    print(f"Correct Predictions: {matrix_info['correct_predictions']}")
    print(f"Total Samples: {matrix_info['total_samples']}")
    print()
    print(matrix_info['dataframe'].to_string())
    print("\n")

def save_confusion_matrices(matrices, output_file):
    """Sauvegarde toutes les matrices de confusion dans un fichier"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("CONFUSION MATRICES - HYBRID STRATEGIES\n")
        f.write("=" * 80 + "\n\n")
        
        for name, matrix_info in matrices.items():
            f.write("=" * 80 + "\n")
            f.write(f"CONFUSION MATRIX: {name}\n")
            f.write("=" * 80 + "\n")
            f.write(f"Accuracy: {matrix_info['accuracy']:.4f} ({matrix_info['accuracy']*100:.1f}%)\n")
            f.write(f"Correct Predictions: {matrix_info['correct_predictions']}\n")
            f.write(f"Total Samples: {matrix_info['total_samples']}\n")
            f.write(f"Labels: {', '.join(matrix_info['labels'])}\n")
            f.write("\n")
            f.write(matrix_info['dataframe'].to_string())
            f.write("\n\n")
        
        # Ajouter un résumé
        f.write("=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Strategy':<25} {'Accuracy':<12} {'Correct':<10} {'Total':<10}\n")
        f.write("-" * 80 + "\n")
        for name, matrix_info in matrices.items():
            f.write(f"{name:<25} {matrix_info['accuracy']*100:>6.1f}%     {matrix_info['correct_predictions']:>6}    {matrix_info['total_samples']:>6}\n")

def save_csv_matrices(matrices, output_dir):
    """Sauvegarde chaque matrice dans un fichier CSV séparé"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    for name, matrix_info in matrices.items():
        csv_file = output_dir / f"confusion_matrix_{name.lower().replace(' ', '_')}.csv"
        matrix_info['dataframe'].to_csv(csv_file, index=True)
        print(f"✅ Matrice {name} sauvegardée dans: {csv_file}")

def main():
    """Fonction principale"""
    try:
        print("🚀 Génération des matrices de confusion des stratégies hybrides\n")
        
        main_results = load_results()
        
        # Générer les matrices
        matrices = generate_confusion_matrices(main_results)
        
        if not matrices:
            print("❌ Aucune matrice de confusion trouvée")
            return
        
        # Afficher toutes les matrices
        for name, matrix_info in matrices.items():
            print_confusion_matrix(name, matrix_info)
        
        # Sauvegarder dans un fichier texte
        output_file = Path("results/hybrid_confusion_matrices.txt")
        save_confusion_matrices(matrices, output_file)
        print(f"✅ Toutes les matrices sauvegardées dans: {output_file}")
        
        # Sauvegarder en CSV
        save_csv_matrices(matrices, "results/confusion_matrices")
        
        # Sauvegarder aussi en format JSON structuré
        json_file = Path("results/hybrid_confusion_matrices.json")
        json_data = {}
        for name, matrix_info in matrices.items():
            json_data[name] = {
                'matrix': matrix_info['matrix'],
                'labels': matrix_info['labels'],
                'accuracy': matrix_info['accuracy'],
                'correct_predictions': matrix_info['correct_predictions'],
                'total_samples': matrix_info['total_samples']
            }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Données JSON sauvegardées dans: {json_file}")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


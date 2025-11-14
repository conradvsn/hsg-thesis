#!/usr/bin/env python3
"""
Script pour générer une visualisation professionnelle des matrices de confusion
Comparaison entre le meilleur et le pire modèle hybride
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import matplotlib.patches as mpatches

# Configuration du style
sns.set_style("white")
plt.rcParams['figure.figsize'] = (18, 8)
plt.rcParams['font.size'] = 13
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 17
plt.rcParams['xtick.labelsize'] = 13
plt.rcParams['ytick.labelsize'] = 13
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

def get_confusion_matrix_data(main_results, strategy_key):
    """Extrait les données de matrice de confusion pour une stratégie"""
    if strategy_key not in main_results:
        return None
    
    data = main_results[strategy_key]
    
    if 'confusion_matrix' not in data:
        return None
    
    matrix = np.array(data['confusion_matrix'])
    labels = data.get('confusion_matrix_labels', ['negative', 'neutral', 'positive'])
    accuracy = data.get('accuracy', 0.0)
    
    return {
        'matrix': matrix,
        'labels': labels,
        'accuracy': accuracy
    }

def create_confusion_matrix_visualization(main_results):
    """Crée la visualisation avec les deux matrices de confusion"""
    
    # Définir les stratégies à comparer
    best_strategy = 'ai_enhanced'  # 83.5% accuracy - le meilleur
    worst_strategy = 'meta_learning'  # 67.9% accuracy - le pire
    
    best_data = get_confusion_matrix_data(main_results, best_strategy)
    worst_data = get_confusion_matrix_data(main_results, worst_strategy)
    
    if best_data is None or worst_data is None:
        raise ValueError("Données de matrices de confusion non trouvées")
    
    # Noms d'affichage
    strategy_names = {
        'ai_enhanced': 'AI Enhanced (Best Model)',
        'meta_learning': 'Meta Learning (Baseline Comparison)'
    }
    
    # Créer la figure avec deux sous-graphiques
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Confusion Matrices Comparison: Best vs Baseline Hybrid Strategies', 
                 fontsize=18, fontweight='bold', y=1.02)
    
    # Palette de couleurs personnalisée - version plus professionnelle
    from matplotlib.colors import LinearSegmentedColormap
    colors_blue = ['#E3F2FD', '#90CAF9', '#42A5F5', '#1E88E5', '#1565C0']
    cmap = LinearSegmentedColormap.from_list('custom_blue', colors_blue, N=256)
    
    # Matrice 1: Meilleur modèle (AI Enhanced)
    ax1 = axes[0]
    matrix1 = best_data['matrix']
    labels1 = [label.title() for label in best_data['labels']]
    accuracy1 = best_data['accuracy']
    
    # Normaliser pour les pourcentages (optionnel - on garde les nombres absolus pour plus de clarté)
    # Créer des annotations avec couleurs adaptatives
    annot1 = []
    for row in matrix1:
        annot_row = []
        for val in row:
            annot_row.append(f'{int(val)}')
        annot1.append(annot_row)
    
    sns.heatmap(matrix1, annot=annot1, fmt='', cmap=cmap, 
                xticklabels=[f'Predicted {l}' for l in labels1],
                yticklabels=[f'Actual {l}' for l in labels1],
                ax=ax1, cbar_kws={'label': 'Count', 'shrink': 0.8},
                annot_kws={'size': 16, 'weight': 'bold'},
                linewidths=3, linecolor='white', vmin=0, vmax=matrix1.max())
    
    ax1.set_title(f'{strategy_names[best_strategy]}\nAccuracy: {accuracy1*100:.1f}%', 
                  fontsize=15, fontweight='bold', pad=15)
    ax1.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Actual Label', fontsize=13, fontweight='bold')
    
    # Ajouter les totaux
    row_sums = matrix1.sum(axis=1)
    col_sums = matrix1.sum(axis=0)
    total = matrix1.sum()
    
    # Ajouter texte avec statistiques
    stats_text = f'Total: {int(total)}\nCorrect: {int(np.trace(matrix1))}\nErrors: {int(total - np.trace(matrix1))}'
    ax1.text(0.98, 0.02, stats_text, transform=ax1.transAxes,
             fontsize=12, verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#E8F5E9', edgecolor='#4CAF50', linewidth=2, alpha=0.9),
             fontweight='bold')
    
    # Matrice 2: Pire modèle (Meta Learning)
    ax2 = axes[1]
    matrix2 = worst_data['matrix']
    labels2 = [label.title() for label in worst_data['labels']]
    accuracy2 = worst_data['accuracy']
    
    # Utiliser une palette différente pour le contraste (Reds pour montrer plus d'erreurs)
    colors_red = ['#FFEBEE', '#FFCDD2', '#EF5350', '#E53935', '#C62828']
    cmap2 = LinearSegmentedColormap.from_list('custom_red', colors_red, N=256)
    
    # Créer des annotations
    annot2 = []
    for row in matrix2:
        annot_row = []
        for val in row:
            annot_row.append(f'{int(val)}')
        annot2.append(annot_row)
    
    sns.heatmap(matrix2, annot=annot2, fmt='', cmap=cmap2,
                xticklabels=[f'Predicted {l}' for l in labels2],
                yticklabels=[f'Actual {l}' for l in labels2],
                ax=ax2, cbar_kws={'label': 'Count', 'shrink': 0.8},
                annot_kws={'size': 16, 'weight': 'bold'},
                linewidths=3, linecolor='white', vmin=0, vmax=matrix2.max())
    
    ax2.set_title(f'{strategy_names[worst_strategy]}\nAccuracy: {accuracy2*100:.1f}%', 
                  fontsize=15, fontweight='bold', pad=15)
    ax2.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Actual Label', fontsize=13, fontweight='bold')
    
    # Ajouter les totaux
    row_sums2 = matrix2.sum(axis=1)
    col_sums2 = matrix2.sum(axis=0)
    total2 = matrix2.sum()
    
    stats_text2 = f'Total: {int(total2)}\nCorrect: {int(np.trace(matrix2))}\nErrors: {int(total2 - np.trace(matrix2))}'
    ax2.text(0.98, 0.02, stats_text2, transform=ax2.transAxes,
             fontsize=12, verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFEBEE', edgecolor='#E53935', linewidth=2, alpha=0.9),
             fontweight='bold')
    
    # Ajuster l'espacement
    plt.tight_layout()
    
    # Sauvegarder en haute résolution
    output_dir = Path("results/visualizations")
    output_dir.mkdir(exist_ok=True)
    
    # PNG haute résolution
    output_file_png = output_dir / "confusion_matrices_comparison.png"
    plt.savefig(output_file_png, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Visualisation PNG sauvegardée: {output_file_png}")
    
    # PDF vectoriel
    output_file_pdf = output_dir / "confusion_matrices_comparison.pdf"
    plt.savefig(output_file_pdf, format='pdf', bbox_inches='tight', facecolor='white')
    print(f"✅ Visualisation PDF sauvegardée: {output_file_pdf}")
    
    # Fermer la figure pour éviter les problèmes d'affichage
    plt.close(fig)
    
    return fig

def create_normalized_comparison(main_results):
    """Crée une version normalisée des matrices (pourcentages)"""
    
    best_strategy = 'ai_enhanced'
    worst_strategy = 'meta_learning'
    
    best_data = get_confusion_matrix_data(main_results, best_strategy)
    worst_data = get_confusion_matrix_data(main_results, worst_strategy)
    
    if best_data is None or worst_data is None:
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Normalized Confusion Matrices (Percentages)', 
                 fontsize=18, fontweight='bold', y=1.02)
    
    # Normaliser les matrices
    matrix1_norm = best_data['matrix'].astype('float') / best_data['matrix'].sum(axis=1)[:, np.newaxis] * 100
    matrix2_norm = worst_data['matrix'].astype('float') / worst_data['matrix'].sum(axis=1)[:, np.newaxis] * 100
    
    labels1 = [label.title() for label in best_data['labels']]
    labels2 = [label.title() for label in worst_data['labels']]
    
    # Matrice 1 normalisée
    sns.heatmap(matrix1_norm, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=[f'Predicted {l}' for l in labels1],
                yticklabels=[f'Actual {l}' for l in labels1],
                ax=axes[0], cbar_kws={'label': 'Percentage (%)'},
                annot_kws={'size': 12, 'weight': 'bold'},
                linewidths=2, linecolor='white')
    
    axes[0].set_title(f'AI Enhanced (Best)\nAccuracy: {best_data["accuracy"]*100:.1f}%', 
                      fontsize=15, fontweight='bold', pad=15)
    axes[0].set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Actual Label', fontsize=13, fontweight='bold')
    
    # Matrice 2 normalisée
    sns.heatmap(matrix2_norm, annot=True, fmt='.1f', cmap='Reds',
                xticklabels=[f'Predicted {l}' for l in labels2],
                yticklabels=[f'Actual {l}' for l in labels2],
                ax=axes[1], cbar_kws={'label': 'Percentage (%)'},
                annot_kws={'size': 12, 'weight': 'bold'},
                linewidths=2, linecolor='white')
    
    axes[1].set_title(f'Meta Learning (Baseline)\nAccuracy: {worst_data["accuracy"]*100:.1f}%', 
                      fontsize=15, fontweight='bold', pad=15)
    axes[1].set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Actual Label', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    
    output_dir = Path("results/visualizations")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "confusion_matrices_normalized.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Visualisation normalisée sauvegardée: {output_file}")
    
    plt.close()

def main():
    """Fonction principale"""
    try:
        print("🎨 Génération des visualisations des matrices de confusion\n")
        
        main_results = load_results()
        
        # Créer la visualisation principale (nombres absolus)
        print("📊 Création de la visualisation principale...")
        fig = create_confusion_matrix_visualization(main_results)
        
        # Créer la version normalisée
        print("\n📊 Création de la version normalisée...")
        create_normalized_comparison(main_results)
        
        print("\n✅ Toutes les visualisations ont été générées avec succès!")
        print("\n💡 Les fichiers sont sauvegardés dans: results/visualizations/")
        print("   - confusion_matrices_comparison.png (haute résolution)")
        print("   - confusion_matrices_comparison.pdf (vectoriel)")
        print("   - confusion_matrices_normalized.png (pourcentages)")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


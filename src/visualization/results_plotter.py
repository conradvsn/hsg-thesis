"""Module de visualisation des résultats."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Dict, Any
import numpy as np
from pathlib import Path

class ResultsVisualizer:
    """Visualiseur des résultats d'analyse de sentiment."""
    
    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
        plt.style.use('seaborn-v0_8')
    
    def plot_performance_comparison(self, results: Dict[str, Any]):
        """Compare les performances des différentes méthodes."""
        
        methods = []
        accuracies = []
        f1_scores = []
        
        # Loughran-McDonald
        if 'loughran_mcdonald' in results:
            lm = results['loughran_mcdonald']
            methods.append('Loughran-McDonald')
            accuracies.append(lm['metrics']['accuracy'])
            f1_scores.append(lm['metrics']['weighted_avg']['f1'])
        
        # ChatGPT
        if 'chatgpt' in results and results['chatgpt']:
            chatgpt = results['chatgpt']
            methods.append('ChatGPT')
            accuracies.append(chatgpt['metrics']['accuracy'])
            f1_scores.append(chatgpt['metrics']['weighted_avg']['f1'])
        
        # Création du graphique
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Accuracy
        bars1 = ax1.bar(methods, accuracies, color=['skyblue', 'lightcoral'])
        ax1.set_title('Accuracy par Méthode')
        ax1.set_ylabel('Accuracy')
        ax1.set_ylim(0, 1)
        
        for bar, acc in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center')
        
        # F1-Score
        bars2 = ax2.bar(methods, f1_scores, color=['skyblue', 'lightcoral'])
        ax2.set_title('F1-Score par Méthode')
        ax2.set_ylabel('F1-Score')
        ax2.set_ylim(0, 1)
        
        for bar, f1 in zip(bars2, f1_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{f1:.3f}', ha='center')
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'performance_comparison.png', dpi=300)
        plt.show()
    
    def plot_class_performance(self, results: Dict[str, Any]):
        """Affiche les performances par classe."""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        methods = ['loughran_mcdonald', 'chatgpt']
        method_names = ['Loughran-McDonald', 'ChatGPT']
        
        for i, (method, name) in enumerate(zip(methods, method_names)):
            if method in results and results[method]:
                data = results[method]['metrics']['per_class']
                
                classes = list(data.keys())
                precisions = [data[cls]['precision'] for cls in classes]
                recalls = [data[cls]['recall'] for cls in classes]
                
                x = np.arange(len(classes))
                width = 0.35
                
                axes[i*2].bar(x - width/2, precisions, width, label='Precision', color='lightblue')
                axes[i*2].bar(x + width/2, recalls, width, label='Recall', color='lightgreen')
                axes[i*2].set_title(f'{name} - Precision vs Recall')
                axes[i*2].set_xticks(x)
                axes[i*2].set_xticklabels(classes)
                axes[i*2].legend()
                axes[i*2].set_ylim(0, 1)
                
                # F1-scores
                f1_scores = [data[cls]['f1'] for cls in classes]
                axes[i*2+1].bar(classes, f1_scores, color='coral')
                axes[i*2+1].set_title(f'{name} - F1-Score par Classe')
                axes[i*2+1].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'class_performance.png', dpi=300)
        plt.show()

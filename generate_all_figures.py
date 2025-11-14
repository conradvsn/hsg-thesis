#!/usr/bin/env python3
"""
Générateur maître de tous les graphiques de thèse
Coordonne la génération complète avec rapport final
"""

import os
from pathlib import Path
import matplotlib.pyplot as plt
from generate_thesis_charts import ThesisVisualization
from generate_advanced_charts import ThesisVisualizationAdvanced

class MasterVisualizationGenerator:
    """Générateur maître pour tous les graphiques de la thèse"""
    
    def __init__(self):
        self.output_dir = Path("thesis_figures")
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialiser les générateurs
        self.basic_vis = ThesisVisualization()
        self.advanced_vis = ThesisVisualizationAdvanced()
        
        self.generated_figures = []
    
    def generate_all_thesis_figures(self):
        """Génère tous les graphiques de la thèse de manière coordonnée"""
        
        print("🎨 === GÉNÉRATION COMPLÈTE DES GRAPHIQUES DE THÈSE ===")
        print(f"📁 Dossier de sortie: {self.output_dir.absolute()}\n")
        
        # Changer vers le dossier de sortie
        os.chdir(self.output_dir)
        
        try:
            # PRIORITÉ 1: Graphiques essentiels
            print("🔥 PRIORITÉ 1: GRAPHIQUES ESSENTIELS")
            print("=" * 60)
            
            # Figure 5.1: Cost-Accuracy (LE PLUS IMPORTANT)
            print("📊 Figure 5.1: Cost-Accuracy Trade-off...")
            fig1, ax1 = self.basic_vis.create_cost_accuracy_scatter("figure_5_1_cost_accuracy_tradeoff.png")
            self.generated_figures.append({
                'number': '5.1',
                'title': 'Cost-Accuracy Trade-off Analysis',
                'file': 'figure_5_1_cost_accuracy_tradeoff.png',
                'priority': 'CRITICAL',
                'chapter': 'Chapter 5, Section 5.2'
            })
            plt.close(fig1)
            
            # Figure 5.2: Performance Comparison
            print("📊 Figure 5.2: Performance Comparison...")
            fig2, ax2 = self.basic_vis.create_performance_bar_chart("figure_5_2_performance_comparison.png")
            self.generated_figures.append({
                'number': '5.2',
                'title': 'Performance Metrics Comparison',
                'file': 'figure_5_2_performance_comparison.png',
                'priority': 'HIGH',
                'chapter': 'Chapter 5, Section 5.2'
            })
            plt.close(fig2)
            
            # Figure 5.3: External Validation
            print("📊 Figure 5.3: External Validation...")
            result = self.basic_vis.create_external_validation_chart("figure_5_3_external_validation.png")
            if result and result[0] is not None:
                fig3, ax3 = result
                self.generated_figures.append({
                    'number': '5.3',
                    'title': 'External Validation Analysis', 
                    'file': 'figure_5_3_external_validation.png',
                    'priority': 'HIGH',
                    'chapter': 'Chapter 5, Section 5.4'
                })
                plt.close(fig3)
            
            # PRIORITÉ 2: Graphiques recommandés
            print("\n🎯 PRIORITÉ 2: GRAPHIQUES RECOMMANDÉS")
            print("=" * 60)
            
            # Figure 4.1: System Architecture
            print("🏗️ Figure 4.1: System Architecture...")
            fig4, ax4 = self.advanced_vis.create_system_architecture("figure_4_1_system_architecture.png")
            self.generated_figures.append({
                'number': '4.1',
                'title': 'Confidence-Based System Architecture',
                'file': 'figure_4_1_system_architecture.png',
                'priority': 'MEDIUM',
                'chapter': 'Chapter 4, Section 4.2'
            })
            plt.close(fig4)
            
            # Figure 5.4: Trigger Analysis
            print("🥧 Figure 5.4: Trigger Analysis...")
            fig5, (ax5a, ax5b) = self.advanced_vis.create_trigger_analysis_pie("figure_5_4_trigger_analysis.png")
            self.generated_figures.append({
                'number': '5.4',
                'title': 'LLM Invocation Trigger Analysis',
                'file': 'figure_5_4_trigger_analysis.png',
                'priority': 'MEDIUM',
                'chapter': 'Chapter 5, Section 5.3'
            })
            plt.close(fig5)
            
            # PRIORITÉ 3: Graphiques supplémentaires
            print("\n⭐ PRIORITÉ 3: GRAPHIQUES SUPPLÉMENTAIRES")
            print("=" * 60)
            
            # Figure 6.1: Error Analysis
            print("📈 Figure 6.1: Error Analysis...")
            fig6, ax6 = self.advanced_vis.create_error_analysis_stacked("figure_6_1_error_analysis.png")
            self.generated_figures.append({
                'number': '6.1',
                'title': 'Error Analysis by Linguistic Category',
                'file': 'figure_6_1_error_analysis.png',
                'priority': 'LOW',
                'chapter': 'Chapter 6, Section 6.3'
            })
            plt.close(fig6)
            
            # Figure 5.5: Latency Analysis
            print("⚡ Figure 5.5: Latency Analysis...")
            fig7, ax7 = self.advanced_vis.create_latency_comparison("figure_5_5_latency_comparison.png")
            self.generated_figures.append({
                'number': '5.5',
                'title': 'Latency Breakdown Analysis',
                'file': 'figure_5_5_latency_comparison.png',
                'priority': 'LOW',
                'chapter': 'Chapter 5, Section 5.2'
            })
            plt.close(fig7)
            
        finally:
            # Retourner au dossier principal
            os.chdir("..")
        
        self.generate_summary_report()
        
    def generate_summary_report(self):
        """Génère un rapport de synthèse des graphiques générés"""
        
        print(f"\n🎉 === GÉNÉRATION TERMINÉE ===")
        print(f"📊 {len(self.generated_figures)} graphiques générés avec succès\n")
        
        # Grouper par priorité
        priority_groups = {'CRITICAL': [], 'HIGH': [], 'MEDIUM': [], 'LOW': []}
        for fig in self.generated_figures:
            priority_groups[fig['priority']].append(fig)
        
        # Afficher le rapport
        for priority, figures in priority_groups.items():
            if figures:
                print(f"🔥 {priority} ({len(figures)} figures):")
                for fig in figures:
                    status = "✅" if Path(self.output_dir / fig['file']).exists() else "❌"
                    print(f"   {status} Figure {fig['number']}: {fig['title']}")
                    print(f"      📁 {fig['file']}")
                    print(f"      📖 {fig['chapter']}")
                print()
        
        # Générer le fichier LaTeX d'insertion
        self.generate_latex_insertion_guide()
        
        print("🏆 RÉSULTAT FINAL:")
        print("   📊 Tous les graphiques sont en haute résolution (300 DPI)")
        print("   📁 Fichiers sauvegardés dans: thesis_figures/")
        print("   📝 Guide LaTeX généré: figure_insertion_guide.tex")
        print("   🎓 Prêt pour insertion dans la thèse!")
    
    def generate_latex_insertion_guide(self):
        """Génère un guide LaTeX pour insérer les figures"""
        
        latex_content = """% Guide d'insertion des figures dans LaTeX
% Généré automatiquement par le système de visualisation de thèse

"""
        
        for fig in self.generated_figures:
            latex_content += f"""
% Figure {fig['number']}: {fig['title']}
% Emplacement suggéré: {fig['chapter']}
\\begin{{figure}}[htbp]
    \\centering
    \\includegraphics[width=0.8\\textwidth]{{figures/{fig['file']}}}
    \\caption{{{fig['title']}}}
    \\label{{fig:{fig['number'].lower().replace('.', '_')}}}
\\end{{figure}}

"""
        
        # Sauvegarder le guide
        guide_path = self.output_dir / "figure_insertion_guide.tex"
        with open(guide_path, 'w', encoding='utf-8') as f:
            f.write(latex_content)
        
        print(f"📝 Guide LaTeX généré: {guide_path}")
    
    def validate_figures(self):
        """Valide que tous les fichiers de figures existent et sont corrects"""
        
        print("\n🔍 VALIDATION DES FIGURES:")
        
        total_size = 0
        valid_count = 0
        
        for fig in self.generated_figures:
            file_path = self.output_dir / fig['file']
            if file_path.exists():
                size = file_path.stat().st_size
                total_size += size
                valid_count += 1
                print(f"   ✅ {fig['file']} ({size/1024:.1f} KB)")
            else:
                print(f"   ❌ {fig['file']} - MANQUANT")
        
        print(f"\n📊 STATISTIQUES:")
        print(f"   ✅ {valid_count}/{len(self.generated_figures)} figures valides")
        print(f"   💾 Taille totale: {total_size/1024/1024:.1f} MB")
        print(f"   🎯 Taux de réussite: {valid_count/len(self.generated_figures)*100:.1f}%")

def main():
    """Fonction principale de génération"""
    
    try:
        generator = MasterVisualizationGenerator()
        generator.generate_all_thesis_figures()
        generator.validate_figures()
        
        print("\n🎓 === MISSION ACCOMPLIE ===")
        print("Tous vos graphiques de thèse sont prêts !")
        
    except Exception as e:
        print(f"❌ Erreur lors de la génération: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
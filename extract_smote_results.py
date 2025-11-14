# extract_smote_results.py
import json
import pandas as pd
from pathlib import Path

def extract_smote_results():
    """Extrait et affiche les résultats SMOTE de manière claire"""
    
    results_dir = Path("results")
    extensions_file = results_dir / "new_advanced_extensions.json"
    
    if not extensions_file.exists():
        print("❌ Fichier new_advanced_extensions.json non trouvé")
        return
    
    # Charger les résultats
    with open(extensions_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Chercher les résultats SMOTE
    smote_key = None
    for key in data.keys():
        if 'smote' in key.lower() or 'imbalance' in key.lower():
            smote_key = key
            break
    
    if not smote_key:
        print("❌ Résultats SMOTE non trouvés dans les extensions")
        print("🔍 Clés disponibles:", list(data.keys()))
        return
    
    smote_results = data[smote_key]
    
    print("🎯 RÉSULTATS DÉTAILLÉS SMOTE ET RÉÉQUILIBRAGE")
    print("=" * 60)
    
    # Analyser les résultats par technique
    techniques_summary = []
    
    for technique_name, results in smote_results.items():
        if isinstance(results, dict):
            print(f"\n📊 {technique_name.upper()}:")
            print("-" * 40)
            
            # Résultats par modèle
            if 'rebalancing_evaluation' in results:
                eval_results = results['rebalancing_evaluation']
                
                for model_name, model_results in eval_results.items():
                    if isinstance(model_results, dict) and 'test_f1_weighted' in model_results:
                        f1_score = model_results['test_f1_weighted']
                        cv_mean = model_results.get('cv_mean', 'N/A')
                        
                        print(f"   {model_name}: F1={f1_score:.3f}, CV={cv_mean}")
                        
                        techniques_summary.append({
                            'technique': technique_name,
                            'model': model_name,
                            'f1_score': f1_score,
                            'cv_mean': cv_mean if cv_mean != 'N/A' else None
                        })
            
            # Résultats statistiques
            if 'statistical_significance' in results:
                stats = results['statistical_significance']
                print(f"   📈 Tests statistiques: {len(stats.get('individual_tests', {}))} comparaisons")
            
            # Qualité des données synthétiques
            if 'synthetic_quality_analysis' in results:
                quality = results['synthetic_quality_analysis']
                print(f"   🔬 Analyse qualité: {len(quality)} techniques évaluées")
    
    # Résumé comparatif
    if techniques_summary:
        print("\n🏆 RÉSUMÉ COMPARATIF DES TECHNIQUES")
        print("=" * 60)
        
        df = pd.DataFrame(techniques_summary)
        
        # Grouper par technique
        for technique in df['technique'].unique():
            technique_data = df[df['technique'] == technique]
            avg_f1 = technique_data['f1_score'].mean()
            print(f"{technique}: F1 moyen = {avg_f1:.3f}")
        
        # Meilleure technique
        best_row = df.loc[df['f1_score'].idxmax()]
        print(f"\n🥇 MEILLEURE: {best_row['technique']} ({best_row['model']}) = {best_row['f1_score']:.3f}")

if __name__ == "__main__":
    extract_smote_results()

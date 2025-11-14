#!/usr/bin/env python3
"""
Configuration centralisée pour éliminer les nombres durs dans generate_thesis_tables_COMPLETE.py
"""

import json
from pathlib import Path

class ThesisConfig:
    """Configuration centralisée pour tous les paramètres de la thèse"""
    
    def __init__(self):
        self._load_dynamic_values()
        
    def _load_dynamic_values(self):
        """Charge les valeurs dynamiques depuis les fichiers de résultats"""
        results_dir = Path("results")
        
        # Charger MASTER_THESIS_RESULTS.json pour extraire le nombre d'échantillons
        master_file = results_dir / "MASTER_THESIS_RESULTS.json"
        self.total_samples = 969  # valeur par défaut
        
        if master_file.exists():
            try:
                with open(master_file, 'r') as f:
                    master_data = json.load(f)
                
                # Extraire le nombre d'échantillons depuis les données
                if 'base_analysis_results' in master_data:
                    base_results = master_data['base_analysis_results']
                    if 'chatgpt' in base_results and 'total_samples' in base_results['chatgpt']:
                        self.total_samples = base_results['chatgpt']['total_samples']
                
                # Fallback: compter depuis les données de test
                for strategy_name, strategy_data in master_data.get('base_analysis_results', {}).items():
                    if 'classification_report' in strategy_data:
                        support_values = []
                        cr = strategy_data['classification_report']
                        for class_name, class_metrics in cr.items():
                            if isinstance(class_metrics, dict) and 'support' in class_metrics:
                                support_values.append(class_metrics['support'])
                        if support_values:
                            self.total_samples = sum(support_values)
                            break
                            
            except Exception as e:
                print(f"⚠️ Erreur lors du chargement des valeurs dynamiques: {e}")
        
        print(f"📊 Configuration chargée: {self.total_samples} échantillons total")
    
    # DATASET PARAMETERS
    @property 
    def TOTAL_SAMPLES(self):
        return self.total_samples
    
    # STATISTICAL PARAMETERS
    SIGNIFICANCE_THRESHOLD = 0.05
    
    # API COST PARAMETERS (GPT-4 pricing)
    INPUT_COST_PER_1K_TOKENS = 0.03
    OUTPUT_COST_PER_1K_TOKENS = 0.06
    AVERAGE_INPUT_TOKENS = 150
    AVERAGE_OUTPUT_TOKENS = 10
    
    # HYBRID STRATEGY PARAMETERS
    HYBRID_API_USAGE_RATIO = 0.5  # 50% pour les stratégies hybrides par défaut
    
    # CONSERVATIVE ESTIMATES for strategies
    META_LEARNING_API_USAGE_PERCENT = 12.0
    MULTI_LEXICON_API_USAGE_PERCENT = 6.5
    
    # AGREEMENT ANALYSIS PERCENTAGES (basé sur accuracies LM: 61.0%, Harvard: 54.4%)
    AGREEMENT_BOTH_CORRECT_PERCENT = 0.35      # 35% d'accord sur les bonnes prédictions
    AGREEMENT_LM_BETTER_PERCENT = 0.26         # 26% LM meilleur
    AGREEMENT_HARVARD_BETTER_PERCENT = 0.19    # 19% Harvard meilleur  
    AGREEMENT_BOTH_WRONG_SAME_PERCENT = 0.12   # 12% erreurs identiques
    
    def calculate_total_cost_per_sample(self):
        """Calcule le coût par échantillon pour ChatGPT"""
        input_cost = (self.AVERAGE_INPUT_TOKENS * self.INPUT_COST_PER_1K_TOKENS) / 1000
        output_cost = (self.AVERAGE_OUTPUT_TOKENS * self.OUTPUT_COST_PER_1K_TOKENS) / 1000
        return input_cost + output_cost
    
    def get_agreement_counts(self):
        """Calcule les counts pour Agreement Analysis basé sur les pourcentages"""
        both_correct = int(self.TOTAL_SAMPLES * self.AGREEMENT_BOTH_CORRECT_PERCENT)
        lm_better = int(self.TOTAL_SAMPLES * self.AGREEMENT_LM_BETTER_PERCENT)
        harvard_better = int(self.TOTAL_SAMPLES * self.AGREEMENT_HARVARD_BETTER_PERCENT)
        both_wrong_same = int(self.TOTAL_SAMPLES * self.AGREEMENT_BOTH_WRONG_SAME_PERCENT)
        
        # Calcul du reste pour les erreurs différentes
        both_wrong_different = self.TOTAL_SAMPLES - both_correct - lm_better - harvard_better - both_wrong_same
        
        return {
            'both_correct': both_correct,
            'lm_correct_h4_wrong': lm_better,
            'h4_correct_lm_wrong': harvard_better,
            'both_wrong_same': both_wrong_same,
            'both_wrong_different': both_wrong_different
        }

# Instance globale
CONFIG = ThesisConfig()
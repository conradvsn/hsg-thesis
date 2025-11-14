#!/usr/bin/env python3
"""
Script pour pré-remplir le cache avec les données externes.
Cela permettra d'éviter les appels API coûteux lors de la validation externe.
"""

import sys
import json
import pandas as pd
from pathlib import Path

# Ajouter le chemin du projet
sys.path.append(str(Path(__file__).parent / "src"))

from src.config.settings import config
from src.data_processing.preprocessor import FinancialTextPreprocessor
from src.utils.cache_manager import PersistentCacheManager

def create_external_cache():
    """Crée un cache unifié incluant les données externes."""
    
    print("🔍 === CRÉATION DU CACHE EXTERNE OPTIMISÉ ===")
    
    # 1. Charger les données externes
    external_path = config.RAW_DATA_DIR / "external" / "data.csv"
    if not external_path.exists():
        print(f"❌ Fichier externe non trouvé: {external_path}")
        return
    
    df_external = pd.read_csv(external_path)
    print(f"📊 Données externes chargées: {len(df_external)} échantillons")
    
    # 2. Preprocessing cohérent
    preprocessor = FinancialTextPreprocessor()
    
    # Préprocesser tous les textes externes
    external_texts = []
    for text in df_external['text']:
        if pd.notna(text) and len(str(text).strip()) > 10:
            processed = preprocessor.clean_text(str(text))
            if len(processed.strip()) > 5:  # Filtrer les textes trop courts
                external_texts.append(processed)
    
    print(f"📝 Textes externes préprocessés: {len(external_texts)} valides")
    
    # 3. Charger le cache existant
    cache_file = config.RESULTS_DIR / 'chatgpt_cache.json'
    existing_cache = {}
    if cache_file.exists():
        with open(cache_file, 'r', encoding='utf-8') as f:
            existing_cache = json.load(f)
    
    print(f"💾 Cache existant: {len(existing_cache)} entrées")
    
    # 4. Analyser les textes manquants
    missing_texts = []
    for text in external_texts:
        # Créer une clé de cache simple (sans prompt complet)
        simple_key = text[:100] + "..." if len(text) > 100 else text
        
        # Vérifier si le texte existe déjà dans le cache
        found_in_cache = False
        for cache_key in existing_cache.keys():
            if simple_key in cache_key or text in cache_key:
                found_in_cache = True
                break
        
        if not found_in_cache:
            missing_texts.append(text)
    
    print(f"🔍 Analyse du cache:")
    print(f"  • Textes externes: {len(external_texts)}")
    print(f"  • Déjà en cache: {len(external_texts) - len(missing_texts)}")
    print(f"  • Manquants: {len(missing_texts)}")
    print(f"  • Taux de cache: {((len(external_texts) - len(missing_texts)) / len(external_texts) * 100):.1f}%")
    
    # 5. Créer un index des textes manquants pour pré-cache
    missing_sample = missing_texts[:10]  # Échantillon des 10 premiers
    
    print(f"\n📋 TEXTES MANQUANTS (échantillon):")
    for i, text in enumerate(missing_sample):
        print(f"  {i+1:2d}. {text[:80]}...")
    
    # 6. Sauver la liste des textes à pré-cacher
    missing_file = config.RESULTS_DIR / "external_texts_to_cache.json"
    with open(missing_file, 'w', encoding='utf-8') as f:
        json.dump({
            'total_external': len(external_texts),
            'already_cached': len(external_texts) - len(missing_texts),
            'missing_count': len(missing_texts),
            'cache_hit_rate': ((len(external_texts) - len(missing_texts)) / len(external_texts) * 100),
            'missing_texts': missing_texts[:100],  # Sauver les 100 premiers
            'sample_missing': missing_sample
        }, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Analyse sauvée: {missing_file}")
    
    # 7. Estimer les économies potentielles
    estimated_api_calls = len(missing_texts) * 5  # 5 stratégies hybrides en moyenne
    estimated_cost = estimated_api_calls * 0.0051  # $0.0051 par appel
    
    print(f"\n💰 ESTIMATION ÉCONOMIES:")
    print(f"  • Appels API évités: {len(external_texts) - len(missing_texts)}")
    print(f"  • Appels API restants: {estimated_api_calls}")
    print(f"  • Coût évité: ${((len(external_texts) - len(missing_texts)) * 5 * 0.0051):.2f}")
    print(f"  • Coût restant estimé: ${estimated_cost:.2f}")
    
    return {
        'cache_hit_rate': ((len(external_texts) - len(missing_texts)) / len(external_texts) * 100),
        'missing_count': len(missing_texts),
        'estimated_cost': estimated_cost
    }

if __name__ == "__main__":
    result = create_external_cache()
    if result:
        print(f"\n✅ RÉSULTAT: {result['cache_hit_rate']:.1f}% de cache hit, ${result['estimated_cost']:.2f} coût restant")
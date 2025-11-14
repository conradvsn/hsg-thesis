#!/usr/bin/env python3
"""
Solution: Mode cache-first pour external validation
Utilise seulement les échantillons qui sont déjà en cache
"""

import json
import pandas as pd
from src.config.settings import config

def create_cache_first_sample():
    """Crée un dataset externe basé sur ce qui est en cache."""
    
    print("🎯 === MODE CACHE-FIRST ===")
    
    # 1. Charger le cache
    cache_file = config.RESULTS_DIR / 'chatgpt_external_cache.json'
    with open(cache_file, 'r', encoding='utf-8') as f:
        cache = json.load(f)
    
    print(f"💾 Cache disponible: {len(cache)} entrées")
    
    # 2. Extraire les textes du cache
    cached_texts = []
    
    for key, entry in cache.items():
        if 'text' in entry:
            text = entry['text']
            cached_texts.append({
                'text': text,
                'cache_key': key,
                'sentiment': entry.get('sentiment', 'neutral')
            })
    
    print(f"📝 Textes extraits du cache: {len(cached_texts)}")
    
    # 3. Créer un DataFrame pour external validation
    df_cached = pd.DataFrame(cached_texts)
    
    # 4. Sauvegarder comme dataset externe filtré
    output_file = config.RAW_DATA_DIR / "external" / "cached_sample.csv"
    df_cached.to_csv(output_file, index=False)
    
    print(f"📁 Dataset cache-first sauvé: {output_file}")
    print(f"🎯 {len(df_cached)} échantillons avec cache à 100%")
    
    # 5. Estimation des coûts
    cost_per_strategy = 0  # 100% cache hit
    total_cost = cost_per_strategy * 8
    
    print(f"\n💰 === ÉCONOMIES ===")
    print(f"💚 Coût par stratégie: ${cost_per_strategy:.2f}")
    print(f"💚 Coût total (8 stratégies): ${total_cost:.2f}")
    print(f"🚀 Cache hit rate: 100%")
    
    return len(df_cached)

def patch_external_validator_for_cache():
    """Indique comment modifier external_validator pour utiliser le mode cache-first."""
    
    print(f"\n📝 === INSTRUCTIONS ===")
    print("Pour activer le mode cache-first:")
    print("1. Modifiez external_validator.py ligne ~515")
    print("2. Changez le fichier source:")
    print("   DE: config.RAW_DATA_DIR / 'external' / 'data.csv'")
    print("   VERS: config.RAW_DATA_DIR / 'external' / 'cached_sample.csv'")
    print("3. Lancez main.py")

if __name__ == "__main__":
    sample_size = create_cache_first_sample()
    patch_external_validator_for_cache()
    
    print(f"\n✅ Prêt pour external validation avec {sample_size} échantillons cachés!")
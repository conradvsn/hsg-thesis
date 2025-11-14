#!/usr/bin/env python3
"""
Cache COMPLET pour external validation - Version budgétaire
"""

import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time

from src.config.settings import config
from src.models.chatgpt_analyzer import ChatGPTAnalyzer

def create_complete_external_cache():
    """Crée un cache complet mais avec sampling intelligent."""
    
    print("🚀 === CACHE COMPLET EXTERNE ===")
    
    # 1. Charger données externes avec même preprocessing que external_validator
    external_file = config.RAW_DATA_DIR / "external" / "data.csv"
    df = pd.read_csv(external_file, encoding='iso-8859-1')
    df.columns = ['sentiment', 'text'] if len(df.columns) >= 2 else df.columns
    
    print(f"📥 Données brutes: {len(df)} échantillons")
    
    # 2. Preprocessing identique à external_validator
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.len() > 10]
    
    # 3. Simuler le filtrage financier - prendre 45% environ
    target_samples = int(len(df) * 0.45)  # ~2600 échantillons
    df_filtered = df.sample(n=target_samples, random_state=42)  # Même seed que external_validator
    
    print(f"📊 Après filtrage simulé: {len(df_filtered)} échantillons")
    
    # 4. Stratégie: Cacher 50% pour avoir un bon taux de cache avec budget raisonnable
    cache_size = min(1500, len(df_filtered) // 2)  # Maximum 1500 échantillons
    df_cache = df_filtered.sample(n=cache_size, random_state=123)
    
    print(f"🎯 Cache prévu: {cache_size} échantillons")
    print(f"💰 Coût estimé: ${cache_size * 0.00051:.2f}")
    
    response = input(f"\n💡 Continuer avec {cache_size} échantillons? (y/n): ")
    if response.lower() != 'y':
        print("❌ Annulé")
        return
    
    # 5. Charger cache existant
    cache_file = config.RESULTS_DIR / 'chatgpt_external_cache.json'
    existing_cache = {}
    
    if cache_file.exists():
        with open(cache_file, 'r', encoding='utf-8') as f:
            existing_cache = json.load(f)
        print(f"💾 Cache existant: {len(existing_cache)} entrées")
    
    # 6. Créer ChatGPT analyzer
    chatgpt = ChatGPTAnalyzer(api_key=config.OPENAI_API_KEY, model='gpt-4o-mini')
    
    # 7. Processer les échantillons
    new_entries = 0
    total_cost = 0
    skipped = 0
    
    for i, (_, row) in enumerate(tqdm(df_cache.iterrows(), total=len(df_cache), desc="Cache externe")):
        text = str(row['text']).strip()
        cache_key = str(hash(text))
        
        if cache_key in existing_cache:
            skipped += 1
            continue
        
        try:
            result = chatgpt.analyze_sentiment(text)
            
            existing_cache[cache_key] = {
                'sentiment': result['sentiment'],
                'confidence': result['confidence'],
                'reasoning': result.get('reasoning', ''),
                'text_preview': text[:100]
            }
            
            new_entries += 1
            total_cost += 0.00051
            
            # Sauvegarde périodique
            if new_entries % 100 == 0:
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(existing_cache, f, ensure_ascii=False, indent=2)
                print(f"\n💾 Sauvegarde: {len(existing_cache)} entrées, coût: ${total_cost:.2f}")
            
            time.sleep(0.1)  # Rate limiting
            
        except Exception as e:
            print(f"\n❌ Erreur: {e}")
            continue
    
    # 8. Sauvegarde finale
    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(existing_cache, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ === CACHE FINALISÉ ===")
    print(f"💾 Entrées totales: {len(existing_cache)}")
    print(f"🆕 Nouvelles entrées: {new_entries}")
    print(f"⏭️  Skipped (déjà en cache): {skipped}")
    print(f"💰 Coût session: ${total_cost:.2f}")
    
    # 9. Estimation efficacité
    total_external = len(df_filtered)
    hit_rate = len(existing_cache) / total_external * 100
    remaining_cost = (total_external - len(existing_cache)) * 0.00051
    
    print(f"\n📊 === PROJECTION VALIDATION EXTERNE ===")
    print(f"🎯 Taux de cache estimé: {hit_rate:.1f}%")
    print(f"💵 Coût restant par stratégie: ${remaining_cost:.2f}")
    print(f"🔄 Total 8 stratégies: ${remaining_cost * 8:.2f}")

if __name__ == "__main__":
    create_complete_external_cache()
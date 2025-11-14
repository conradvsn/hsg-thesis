#!/usr/bin/env pyth    # 5. Charger le cache externe
    cache_file = config.RESULTS_DIR / 'chatgpt_external_cache.json'3
"""
Script de debug pour identifier le problème de cache avec les données externes
"""

import json
import pandas as pd
from pathlib import Path
from src.config.settings import config
from src.data_processing.preprocessor import FinancialTextPreprocessor
import hashlib

def create_cache_key(text: str) -> int:
    """Crée une clé de cache comme ChatGPTAnalyzer."""
    return hash(text)

def main():
    print("🔍 === DIAGNOSTIC CACHE EXTERNE ===")
    
    # 1. Charger le cache
    cache_file = config.RESULTS_DIR / 'chatgpt_sentiment_cache.json'
    if not cache_file.exists():
        print(f"❌ Cache non trouvé: {cache_file}")
        return
    
    with open(cache_file, 'r', encoding='utf-8') as f:
        cache = json.load(f)
    
    print(f"✅ Cache chargé: {len(cache)} entrées")
    
    # 2. Charger les données externes
    external_file = config.RAW_DATA_DIR / "external" / "data.csv"
    if not external_file.exists():
        print(f"❌ Données externes non trouvées: {external_file}")
        return
    
    df = pd.read_csv(external_file, encoding='iso-8859-1')
    df.columns = ['sentiment', 'text'] if len(df.columns) >= 2 else df.columns
    print(f"✅ Données externes chargées: {len(df)} échantillons")
    
    # 3. Préprocesser comme dans external_validator
    preprocessor = FinancialTextPreprocessor()
    
    # Appliquer le même préprocessing que external_validator
    df = df.copy()
    df['text_original'] = df['text'].copy()
    
    # Nettoyage et préprocessing
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.len() > 10]
    
    # Prendre un échantillon représentatif (sans filtrage financier pour le diagnostic)
    df_filtered = df.sample(n=min(500, len(df)), random_state=42).copy()
    
    print(f"📊 Échantillon de test: {len(df_filtered)} échantillons")
    
    # 4. Tester la correspondance des clés
    cache_hits = 0
    cache_misses = 0
    
    print("\n🔍 Test des 20 premiers échantillons:")
    for i, (_, row) in enumerate(df_filtered.head(20).iterrows()):
        text = row['text']
        cache_key = create_cache_key(text)
        
        if cache_key in cache:
            cache_hits += 1
            status = "✅ HIT"
        else:
            cache_misses += 1
            status = "❌ MISS"
        
        print(f"  {i+1:2d}. {status} | Text: {text[:50]}...")
        if i < 5:  # Afficher la clé pour les 5 premiers
            print(f"       Key: {cache_key}")
    
    # 5. Test sur tout le dataset filtré
    print(f"\n📊 === RÉSULTATS COMPLETS ===")
    total_hits = 0
    total_samples = len(df_filtered)
    
    for _, row in df_filtered.iterrows():
        text = row['text']
        cache_key = create_cache_key(text)
        if cache_key in cache:
            total_hits += 1
    
    hit_rate = (total_hits / total_samples) * 100
    
    print(f"📈 Échantillons testés: {total_samples}")
    print(f"💾 Cache hits: {total_hits}")
    print(f"❌ Cache misses: {total_samples - total_hits}")
    print(f"📊 Taux de cache: {hit_rate:.1f}%")
    
    # 6. Analyser le contenu du cache
    print(f"\n🔍 === ANALYSE DU CACHE ===")
    sample_keys = list(cache.keys())[:5]
    print("Exemples de clés dans le cache:")
    for i, key in enumerate(sample_keys):
        print(f"  {i+1}. {key}")
        if 'text' in cache[key]:
            print(f"     Text: {cache[key]['text'][:50]}...")
        else:
            print(f"     Data: {str(cache[key])[:50]}...")
    
    # 7. Calculer le coût estimé
    api_calls_needed = total_samples - total_hits
    cost_per_call = 0.00051  # Prix pour gpt-4o-mini
    estimated_cost = api_calls_needed * cost_per_call
    
    print(f"\n💰 === ESTIMATION COÛT ===")
    print(f"🔧 Appels API nécessaires: {api_calls_needed}")
    print(f"💵 Coût estimé: ${estimated_cost:.2f}")
    
    if hit_rate < 20:
        print("\n🚨 === DIAGNOSTIC ===")
        print("❌ Le cache n'est PAS efficace pour les données externes!")
        print("💡 Raison: Les textes externes sont différents des données internes")
        print("🔧 Solution: Pré-cacher les données externes ou utiliser un mode sans cache")

if __name__ == "__main__":
    main()
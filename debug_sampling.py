#!/usr/bin/env python3
"""
Diagnostic pour comprendre pourquoi le cache ne fonctionne pas
"""

import json
import pandas as pd
from src.config.settings import config

def debug_cache_sampling():
    """Debug les différences entre cache et échantillon de test."""
    
    print("🔍 === DIAGNOSTIC CACHE SAMPLING ===")
    
    # 1. Charger le cache
    cache_file = config.RESULTS_DIR / 'chatgpt_external_cache.json'
    with open(cache_file, 'r', encoding='utf-8') as f:
        cache = json.load(f)
    
    print(f"💾 Cache: {len(cache)} entrées")
    
    # 2. Charger données externes
    external_file = config.RAW_DATA_DIR / "external" / "data.csv"
    df = pd.read_csv(external_file, encoding='iso-8859-1')
    df.columns = ['sentiment', 'text'] if len(df.columns) >= 2 else df.columns
    
    # Preprocessing
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.len() > 10]
    
    print(f"📊 Données nettoyées: {len(df)}")
    
    # 3. Tester différents échantillonnages
    print("\n🔬 Test échantillonnages...")
    
    # Test 1: Random state 42 (comme dans test)
    df_test42 = df.sample(n=min(100, len(df)), random_state=42)
    hits_42 = 0
    for _, row in df_test42.iterrows():
        cache_key = str(hash(str(row['text']).strip()))
        if cache_key in cache:
            hits_42 += 1
    
    print(f"Random state 42: {hits_42}/100 hits ({hits_42}%)")
    
    # Test 2: Random state 123 (celui du cache)
    df_test123 = df.sample(n=min(100, len(df)), random_state=123)
    hits_123 = 0
    for _, row in df_test123.iterrows():
        cache_key = str(hash(str(row['text']).strip()))
        if cache_key in cache:
            hits_123 += 1
    
    print(f"Random state 123: {hits_123}/100 hits ({hits_123}%)")
    
    # Test 3: Premiers 100 échantillons
    df_first = df.head(100)
    hits_first = 0
    for _, row in df_first.iterrows():
        cache_key = str(hash(str(row['text']).strip()))
        if cache_key in cache:
            hits_first += 1
    
    print(f"Premiers 100: {hits_first}/100 hits ({hits_first}%)")
    
    # 4. Analyser le contenu du cache
    print(f"\n📋 === ANALYSE CACHE ===")
    sample_cache_keys = list(cache.keys())[:5]
    
    print("Exemples de clés dans cache:")
    for key in sample_cache_keys:
        if 'text_preview' in cache[key]:
            text = cache[key]['text_preview']
            print(f"  {key}: {text[:50]}...")
    
    # 5. Tester avec des textes du cache
    print(f"\n🔄 === TEST REVERSE ===")
    reverse_hits = 0
    
    for i, (key, entry) in enumerate(list(cache.items())[:10]):
        if 'text_preview' in entry:
            text = entry['text_preview']
            calculated_key = str(hash(text))
            if calculated_key == key:
                reverse_hits += 1
                print(f"✅ Match {i+1}: {text[:30]}...")
            else:
                print(f"❌ No match {i+1}: {text[:30]}...")
    
    print(f"\nReverse matches: {reverse_hits}/10")

if __name__ == "__main__":
    debug_cache_sampling()
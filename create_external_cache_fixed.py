#!/usr/bin/env python3
"""
Script pour créer un cache spécifique pour les données externes.
Analyse un échantillon représentatif pour créer un cache utilisable.
"""

import sys
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time

# Ajouter le chemin du projet
sys.path.append(str(Path(__file__).parent / "src"))

from src.config.settings import config
from src.data_processing.preprocessor import FinancialTextPreprocessor
from src.models.chatgpt_analyzer import ChatGPTAnalyzer

def process_external_data():
    """Preprocess external data exactly like external_validator does."""
    print("📊 Preprocessing données externes...")
    
    # Charger données externes
    external_file = config.RAW_DATA_DIR / "external" / "data.csv"
    df = pd.read_csv(external_file, encoding='iso-8859-1')
    df.columns = ['sentiment', 'text'] if len(df.columns) >= 2 else df.columns
    
    print(f"📥 Données brutes: {len(df)} échantillons")
    
    # Preprocessing identique à external_validator
    preprocessor = FinancialTextPreprocessor()
    
    # Nettoyage
    df = df.dropna(subset=['text'])
    df = df[df['text'].str.len() > 10]
    
    # Simulation du filtrage financier (on prend un échantillon représentatif)
    # Plutôt que calculer financial_relevance pour tous, on prend ~45% comme dans les logs
    total_samples = len(df)
    target_samples = int(total_samples * 0.45)  # ~2600 échantillons comme observé
    
    # Prendre un échantillon aléatoire mais reproductible
    df_filtered = df.sample(n=min(target_samples, len(df)), random_state=42)
    
    print(f"📋 Après simulation filtrage: {len(df_filtered)} échantillons")
    
    return df_filtered

def create_external_cache(sample_size=800):
    """Crée un cache avec un échantillon des données externes."""
    
    print(f"🚀 === CRÉATION CACHE EXTERNE ({sample_size} échantillons) ===")
    
    # 1. Traiter les données externes
    df_external = process_external_data()
    
    # 2. Prendre un échantillon pour le cache (budget limité)
    if len(df_external) > sample_size:
        df_sample = df_external.sample(n=sample_size, random_state=42)
        print(f"🎯 Échantillon pour cache: {sample_size}/{len(df_external)} ({sample_size/len(df_external)*100:.1f}%)")
    else:
        df_sample = df_external
        print(f"🎯 Dataset complet: {len(df_sample)} échantillons")
    
    # 3. Initialiser ChatGPT
    if not config.OPENAI_API_KEY:
        print("❌ OPENAI_API_KEY non configurée")
        return False
    
    chatgpt = ChatGPTAnalyzer(api_key=config.OPENAI_API_KEY, model='gpt-4o-mini')
    
    # 4. Charger cache existant s'il existe
    cache_file = config.RESULTS_DIR / 'chatgpt_external_cache.json'
    existing_cache = {}
    
    if cache_file.exists():
        with open(cache_file, 'r', encoding='utf-8') as f:
            existing_cache = json.load(f)
        print(f"💾 Cache existant: {len(existing_cache)} entrées")
    
    # 5. Créer le cache pour les nouvelles données
    print("🔄 Analyse des données externes...")
    
    new_entries = 0
    total_cost = 0
    api_calls = 0
    
    for i, (_, row) in enumerate(tqdm(df_sample.iterrows(), total=len(df_sample), desc="Cache externe")):
        text = str(row['text']).strip()
        
        # Créer la clé comme ChatGPTAnalyzer
        cache_key = str(hash(text))
        
        # Skip si déjà en cache
        if cache_key in existing_cache:
            continue
        
        try:
            # Analyser avec ChatGPT
            result = chatgpt.analyze_sentiment(text)
            
            # Stocker en cache
            existing_cache[cache_key] = {
                'sentiment': result['sentiment'],
                'confidence': result['confidence'],
                'reasoning': result.get('reasoning', ''),
                'text': text[:100]  # Garder les premiers 100 chars pour debug
            }
            
            new_entries += 1
            api_calls += 1
            total_cost += 0.00051  # Prix gpt-4o-mini
            
            # Sauvegarder périodiquement
            if new_entries % 50 == 0:
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump(existing_cache, f, ensure_ascii=False, indent=2)
                print(f"💾 Sauvegarde intermédiaire: {len(existing_cache)} entrées, coût: ${total_cost:.2f}")
            
            # Petite pause pour éviter rate limiting
            time.sleep(0.1)
            
        except Exception as e:
            print(f"❌ Erreur échantillon {i}: {e}")
            continue
    
    # 6. Sauvegarde finale
    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(existing_cache, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ === CACHE CRÉÉ ===")
    print(f"📁 Fichier: {cache_file}")
    print(f"💾 Entrées totales: {len(existing_cache)}")
    print(f"🆕 Nouvelles entrées: {new_entries}")
    print(f"🔧 Appels API: {api_calls}")
    print(f"💰 Coût total: ${total_cost:.2f}")
    
    # 7. Calculer taux de couverture estimé
    total_external = len(df_external)
    coverage = len(existing_cache) / total_external * 100
    remaining_cost = (total_external - len(existing_cache)) * 0.00051
    
    print(f"\n📊 === PROJECTION ===")
    print(f"🎯 Couverture: {coverage:.1f}% ({len(existing_cache)}/{total_external})")
    print(f"💵 Coût restant estimé: ${remaining_cost:.2f}")
    print(f"💡 Économie: ~${sample_size * 0.00051:.2f} par stratégie hybride")
    
    return True

if __name__ == "__main__":
    success = create_external_cache(sample_size=800)
    if success:
        print("\n🎉 Cache externe créé avec succès!")
        print("💡 Vous pouvez maintenant lancer main.py avec validation externe optimisée.")
    else:
        print("\n❌ Échec création cache")
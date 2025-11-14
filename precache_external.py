#!/usr/bin/env python3
"""
Script pour pré-remplir le cache ChatGPT avec les données externes.
Exécute ChatGPT une seule fois sur toutes les données externes pour créer un cache unifié.
"""

import sys
import json
import asyncio
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Ajouter le chemin du projet
sys.path.append(str(Path(__file__).parent / "src"))

from src.config.settings import config
from src.data_processing.preprocessor import FinancialTextPreprocessor
from src.models.chatgpt_analyzer import ChatGPTAnalyzer

def create_external_precache():
    """Crée un pré-cache pour les données externes."""
    
    print("🚀 === PRÉ-CACHE DONNÉES EXTERNES ===")
    
    # 1. Charger les données externes
    external_path = config.RAW_DATA_DIR / "external" / "data.csv"
    df_external = pd.read_csv(external_path)
    print(f"📊 Données externes: {len(df_external)} échantillons")
    
    # 2. Preprocessing
    preprocessor = FinancialTextPreprocessor()
    external_texts = []
    
    for text in df_external['text']:
        if pd.notna(text) and len(str(text).strip()) > 10:
            processed = preprocessor.clean_text(str(text))
            if len(processed.strip()) > 5:
                external_texts.append(processed)
    
    print(f"📝 Textes valides: {len(external_texts)}")
    
    # 3. Prendre un échantillon représentatif pour commencer
    sample_size = min(1000, len(external_texts))  # Commencer avec 1000 échantillons
    external_sample = external_texts[:sample_size]
    
    print(f"🎯 Échantillon pour pré-cache: {sample_size}")
    
    # 4. Initialiser ChatGPT analyzer
    chatgpt = ChatGPTAnalyzer(api_key=config.OPENAI_API_KEY)
    
    # 5. Pré-cacher les échantillons
    print("💾 Création du pré-cache...")
    
    results = []
    costs = []
    
    for i, text in enumerate(tqdm(external_sample, desc="Pré-cache")):
        try:
            result = chatgpt.analyze_sentiment(text)
            results.append({
                'text': text,
                'sentiment': result.get('sentiment', 'neutral'),
                'confidence': result.get('confidence', 0.5),
                'reasoning': result.get('reasoning', '')
            })
            
            # Estimer le coût
            costs.append(0.0051)  # Coût par appel
            
            # Sauvegarder progressivement tous les 50 échantillons
            if (i + 1) % 50 == 0:
                interim_cache_file = config.RESULTS_DIR / f'chatgpt_external_cache_interim_{i+1}.json'
                chatgpt.cache_manager.force_save()  # Utiliser la méthode correcte
                print(f"  💾 Sauvegarde intermédiaire: {i+1}/{sample_size}")
                
        except Exception as e:
            print(f"  ⚠️ Erreur sur échantillon {i}: {e}")
            continue
    
    # 6. Sauver le cache externe final
    external_cache_file = config.RESULTS_DIR / 'chatgpt_external_cache.json'
    chatgpt.cache_manager.force_save()  # Utiliser la méthode correcte
    
    # 7. Statistiques finales
    total_cost = sum(costs)
    print(f"\n✅ PRÉ-CACHE TERMINÉ:")
    print(f"  • Échantillons traités: {len(results)}")
    print(f"  • Coût total: ${total_cost:.2f}")
    print(f"  • Cache sauvé: {external_cache_file}")
    print(f"  • Économies futures: ${(len(external_texts) - sample_size) * 5 * 0.0051:.2f}")
    
    # 8. Créer un cache unifié
    unified_cache = {}
    
    # Charger le cache principal
    main_cache_file = config.RESULTS_DIR / 'chatgpt_cache.json'
    if main_cache_file.exists():
        with open(main_cache_file, 'r', encoding='utf-8') as f:
            unified_cache.update(json.load(f))
    
    # Charger le cache externe
    if external_cache_file.exists():
        with open(external_cache_file, 'r', encoding='utf-8') as f:
            external_cache = json.load(f)
            unified_cache.update(external_cache)
    
    # Sauver le cache unifié
    unified_cache_file = config.RESULTS_DIR / 'chatgpt_unified_cache.json'
    with open(unified_cache_file, 'w', encoding='utf-8') as f:
        json.dump(unified_cache, f, indent=2, ensure_ascii=False)
    
    print(f"🎯 Cache unifié créé: {len(unified_cache)} entrées totales")
    print(f"💰 Économies estimées pour validation complète: ${(len(external_texts) * 5 * 0.0051 - total_cost):.2f}")
    
    return {
        'processed': len(results),
        'cost': total_cost,
        'cache_file': str(unified_cache_file),
        'estimated_savings': (len(external_texts) * 5 * 0.0051 - total_cost)
    }

if __name__ == "__main__":
    result = create_external_precache()
    print(f"\n🏆 RÉSULTAT: {result}")
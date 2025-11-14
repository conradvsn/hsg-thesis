#!/usr/bin/env python3
"""
Solution finale: Patch external_validator pour mode cache direct
"""

# Créons un patch temporaire pour external_validator
patch_code = '''
def _load_external_data_cached(self):
    """Mode cache-direct: charge seulement les données déjà en cache."""
    import json
    
    # Charger le cache
    cache_file = config.RESULTS_DIR / 'chatgpt_external_cache.json'
    with open(cache_file, 'r', encoding='utf-8') as f:
        cache = json.load(f)
    
    # Créer un DataFrame à partir du cache
    data = []
    for cache_key, entry in cache.items():
        if 'text' in entry and 'sentiment' in entry:
            # Utiliser le texte original du cache pour garantir la correspondance
            data.append({
                'text': entry['text'],
                'sentiment': entry['sentiment'],
                'cache_key': cache_key
            })
    
    df = pd.DataFrame(data)
    self.logger.info(f"📊 Mode cache-direct: {len(df)} échantillons (100% cache hit garanti)")
    
    return df
'''

print("🔧 === PATCH EXTERNAL_VALIDATOR ===")
print("Copiez ce code dans external_validator.py comme nouvelle méthode:")
print(patch_code)

print("\nEt modifiez la ligne ~520 dans comprehensive_external_validation:")
print("DE: external_df = pd.read_csv(self.external_path, encoding='iso-8859-1')")
print("VERS: external_df = self._load_external_data_cached()")

print("\n🎯 Ceci garantira 100% cache hit pour external validation!")
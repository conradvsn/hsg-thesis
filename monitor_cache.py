#!/usr/bin/env python3
"""
Moniteur du cache externe en cours de création
"""

import json
import time
from pathlib import Path
from src.config.settings import config

def monitor_cache():
    """Surveille le progrès du cache externe."""
    
    cache_file = config.RESULTS_DIR / 'chatgpt_external_cache.json'
    
    if not cache_file.exists():
        print("❌ Aucun cache trouvé")
        return
    
    print("📊 === MONITORING CACHE EXTERNE ===")
    print("Pressez Ctrl+C pour arrêter\n")
    
    last_size = 0
    
    try:
        while True:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cache = json.load(f)
            
            current_size = len(cache)
            
            if current_size > last_size:
                progress = (current_size / 1313) * 100  # Sur 1313 prévus
                cost = current_size * 0.00051
                print(f"💾 Cache: {current_size:4d} entrées | {progress:5.1f}% | ${cost:.2f}")
                last_size = current_size
            
            time.sleep(10)  # Vérifier toutes les 10 secondes
            
    except KeyboardInterrupt:
        print(f"\n✅ Monitoring arrêté. Cache final: {current_size} entrées")
    except Exception as e:
        print(f"❌ Erreur: {e}")

if __name__ == "__main__":
    monitor_cache()
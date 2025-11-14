"""Gestionnaire de cache persistant pour les analyses de sentiment."""

import json
import pickle
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
from datetime import datetime
import pandas as pd

class PersistentCacheManager:
    """Gestionnaire de cache persistant avec sauvegarde automatique."""
    
    def __init__(self, cache_dir: Path, cache_name: str = "sentiment_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_name = cache_name
        self.logger = logging.getLogger(__name__)
        
        # Fichiers de cache
        self.json_cache_file = self.cache_dir / f"{cache_name}.json"
        self.pickle_cache_file = self.cache_dir / f"{cache_name}.pkl"
        self.metadata_file = self.cache_dir / f"{cache_name}_metadata.json"
        
        # Cache en mémoire
        self.cache = {}
        self.metadata = {
            'created': None,
            'last_updated': None,
            'total_entries': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'text_hashes': set()  # Pour éviter les doublons
        }
        
        # Créer le répertoire de cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Charger le cache existant
        self._load_cache()
        
        self.logger.info(f"💾 Cache Manager initialisé: {len(self.cache)} entrées en mémoire")
    
    def _generate_text_hash(self, text: str) -> str:
        """Génère un hash unique pour un texte."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _load_cache(self):
        """Charge le cache depuis les fichiers persistants."""
        
        # Essayer de charger depuis JSON (priorité)
        if self.json_cache_file.exists():
            try:
                with open(self.json_cache_file, 'r', encoding='utf-8') as f:
                    self.cache = json.load(f)
                    
                # Convertir les clés string en int si nécessaire
                if self.cache and isinstance(list(self.cache.keys())[0], str):
                    if list(self.cache.keys())[0].isdigit():
                        self.cache = {int(k): v for k, v in self.cache.items()}
                        
                self.logger.info(f"✅ Cache JSON chargé: {len(self.cache)} entrées")
                
            except Exception as e:
                self.logger.error(f"❌ Erreur chargement cache JSON: {e}")
                self.cache = {}
        
        # Fallback: essayer pickle
        elif self.pickle_cache_file.exists():
            try:
                with open(self.pickle_cache_file, 'rb') as f:
                    self.cache = pickle.load(f)
                self.logger.info(f"✅ Cache Pickle chargé: {len(self.cache)} entrées")
            except Exception as e:
                self.logger.error(f"❌ Erreur chargement cache Pickle: {e}")
                self.cache = {}
        
        # Charger les métadonnées
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    loaded_metadata = json.load(f)
                    self.metadata.update(loaded_metadata)
                    # Convertir set depuis list
                    if 'text_hashes' in loaded_metadata:
                        self.metadata['text_hashes'] = set(loaded_metadata['text_hashes'])
            except Exception as e:
                self.logger.warning(f"⚠️ Erreur chargement métadonnées: {e}")
    
    def _save_cache(self):
        """Sauvegarde le cache sur disque."""
        try:
            # Sauvegarde JSON (format lisible)
            with open(self.json_cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, indent=2, default=str, ensure_ascii=False)
            
            # Sauvegarde Pickle (backup binaire)
            with open(self.pickle_cache_file, 'wb') as f:
                pickle.dump(self.cache, f)
            
            # Sauvegarde métadonnées
            metadata_to_save = self.metadata.copy()
            metadata_to_save['text_hashes'] = list(self.metadata['text_hashes'])  # set -> list
            metadata_to_save['last_updated'] = datetime.now().isoformat()
            metadata_to_save['total_entries'] = len(self.cache)
            
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata_to_save, f, indent=2, ensure_ascii=False)
            
            #self.logger.info(f"💾 Cache sauvegardé: {len(self.cache)} entrées")
            
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde cache: {e}")
    
    def get(self, key: Any, default: Any = None) -> Any:
        """Récupère une valeur du cache."""
        if key in self.cache:
            self.metadata['cache_hits'] += 1
            return self.cache[key]
        else:
            self.metadata['cache_misses'] += 1
            return default
    
    def put(self, key: Any, value: Any, text: str = None):
        """Ajoute une valeur au cache."""
        self.cache[key] = value
        
        # Ajouter le hash du texte pour éviter les doublons
        if text:
            text_hash = self._generate_text_hash(text)
            self.metadata['text_hashes'].add(text_hash)
        
        # Sauvegarde automatique tous les 10 ajouts
        if len(self.cache) % 10 == 0:
            self._save_cache()
    
    def is_text_cached(self, text: str) -> bool:
        """Vérifie si un texte est déjà en cache."""
        text_hash = self._generate_text_hash(text)
        return text_hash in self.metadata['text_hashes']
    
    def batch_put(self, items: Dict[Any, Any], texts: List[str] = None):
        """Ajoute plusieurs items au cache."""
        self.cache.update(items)
        
        # Ajouter les hashs des textes
        if texts:
            for text in texts:
                text_hash = self._generate_text_hash(text)
                self.metadata['text_hashes'].add(text_hash)
        
        # Sauvegarde après batch
        self._save_cache()
    
    def exists(self, key: Any) -> bool:
        """Vérifie si une clé existe dans le cache."""
        return key in self.cache
    
    def size(self) -> int:
        """Retourne la taille du cache."""
        return len(self.cache)
    
    def clear(self):
        """Vide le cache."""
        self.cache.clear()
        self.metadata['text_hashes'].clear()
        self._save_cache()
    
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques du cache."""
        total_requests = self.metadata['cache_hits'] + self.metadata['cache_misses']
        hit_rate = self.metadata['cache_hits'] / total_requests if total_requests > 0 else 0
        
        return {
            'cache_size': len(self.cache),
            'cache_hits': self.metadata['cache_hits'],
            'cache_misses': self.metadata['cache_misses'],
            'hit_rate': hit_rate,
            'created': self.metadata.get('created'),
            'last_updated': self.metadata.get('last_updated'),
            'unique_texts': len(self.metadata['text_hashes'])
        }
    
    def force_save(self):
        """Force la sauvegarde du cache."""
        self._save_cache()
    
    def __del__(self):
        """Sauvegarde automatique lors de la destruction."""
        try:
            self._save_cache()
        except:
            pass  # Éviter les erreurs lors de la fermeture

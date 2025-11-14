"""Analyseur ChatGPT avec cache persistant intégré."""
from openai import OpenAI
from typing import Dict, List, Optional, Any
import time
import re
import os
from pathlib import Path
import sys

# Ajouter le chemin pour importer le cache manager
sys.path.append(str(Path(__file__).parent.parent))
from utils.cache_manager import PersistentCacheManager

class ChatGPTAnalyzer:
    """Analyseur de sentiment utilisant ChatGPT avec cache persistant."""
    
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", cache_dir: str = "results"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.system_prompt = self._create_system_prompt()
        
        # Cache persistant intégré
        self.cache_manager = PersistentCacheManager(
            cache_dir=Path(cache_dir),
            cache_name="chatgpt_sentiment_cache"
        )
        
        # Statistiques de session
        self.session_api_calls = 0
        self.session_cache_hits = 0
    
    def _create_system_prompt(self) -> str:
        """Crée le prompt système pour l'analyse financière."""
        return """You are an expert financial sentiment analyzer. 
        Analyze the sentiment of financial texts and classify them as positive, negative, or neutral.
         
        Respond with:
        Sentiment: [positive/negative/neutral]
        Confidence: [0.0-1.0]
        Reasoning: [brief explanation]"""
    
    def analyze_sentiment(self, text: str, text_index: Optional[int] = None) -> Dict[str, Any]:
        """Analyse le sentiment avec cache persistant (optionnel)."""
        
        # Si pas de cache (validation externe), aller direct aux API
        if self.cache_manager is None:
            return self._direct_api_call(text, text_index)
        
        # Utiliser l'index comme clé de cache si disponible
        cache_key = text_index if text_index is not None else hash(text)
        
        # Vérifier le cache d'abord
        cached_result = self.cache_manager.get(cache_key)
        if cached_result is not None:
            self.session_cache_hits += 1
            cached_result['from_cache'] = True
            return cached_result
        
        # Vérifier si le texte existe déjà (par hash)
        if self.cache_manager.is_text_cached(text):
            # Chercher dans tout le cache
            for key, result in self.cache_manager.cache.items():
                if result.get('original_text_hash') == self.cache_manager._generate_text_hash(text):
                    self.session_cache_hits += 1
                    result['from_cache'] = True
                    # Mettre en cache avec la nouvelle clé aussi
                    self.cache_manager.put(cache_key, result, text)
                    return result
        
        # Pas en cache : faire l'appel API
        try:
            self.session_api_calls += 1
            # API call vers OpenAI
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"Analyze: {text}"}
                ],
                temperature=0.1,
                max_tokens=150
            )
            
            content = response.choices[0].message.content
            result = self._parse_response(content)
            
            # Enrichir avec métadonnées
            result.update({
                'from_cache': False,
                'text_index': text_index,
                'original_text': text[:100] + '...' if len(text) > 100 else text,
                'original_text_hash': self.cache_manager._generate_text_hash(text),
                'api_call_timestamp': time.time()
            })
            
            # Mettre en cache seulement si cache disponible
            if self.cache_manager is not None:
                self.cache_manager.put(cache_key, result, text)
            
            return result
            
        except Exception as e:
            error_result = {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'reasoning': f'Error: {str(e)}',
                'from_cache': False,
                'error': True
            }
            
            # Mettre en cache même les erreurs seulement si cache disponible
            if self.cache_manager is not None:
                self.cache_manager.put(cache_key, error_result, text)
            
            return error_result
    
    def _direct_api_call(self, text: str, text_index: Optional[int] = None) -> Dict[str, Any]:
        """Appel API direct sans cache (pour validation externe)."""
        try:
            self.session_api_calls += 1
            # API call vers OpenAI
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"Analyze: {text}"}
                ],
                temperature=0.1,
                max_tokens=150
            )
            
            content = response.choices[0].message.content
            result = self._parse_response(content)
            
            # Enrichir avec métadonnées
            result.update({
                'from_cache': False,
                'text_index': text_index,
                'original_text': text[:100] + '...' if len(text) > 100 else text,
                'api_call_timestamp': time.time()
            })
            
            return result
            
        except Exception as e:
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'reasoning': f'API Error: {str(e)}',
                'from_cache': False,
                'error': True
            }
    
    def _parse_response(self, content: str) -> Dict[str, Any]:
        """Parse la réponse de ChatGPT."""
        sentiment_match = re.search(r'Sentiment:\s*(\w+)', content, re.IGNORECASE)
        confidence_match = re.search(r'Confidence:\s*([0-9.]+)', content)
        reasoning_match = re.search(r'Reasoning:\s*(.+)', content, re.IGNORECASE)
        
        sentiment = sentiment_match.group(1).lower() if sentiment_match else 'neutral'
        confidence = float(confidence_match.group(1)) if confidence_match else 0.5
        reasoning = reasoning_match.group(1) if reasoning_match else 'No reasoning provided'
        
        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'reasoning': reasoning
        }
    
    def batch_analyze(self, texts: List[str], delay: float = 1.0) -> List[Dict[str, Any]]:
        """Analyse par batch avec cache persistant."""
        results = []
        total = len(texts)
        cached_count = 0
        api_calls_count = 0
        
        print(f"🚀 Analyse batch: {total} textes")
        
        for i, text in enumerate(texts):
            result = self.analyze_sentiment(text, text_index=i)
            results.append(result)
            
            if result.get('from_cache', False):
                cached_count += 1
            else:
                api_calls_count += 1
                # Délai seulement pour les appels API
                if i < total - 1 and not result.get('from_cache', False):
                    time.sleep(delay)
            
            # Progress avec stats
            if (i + 1) % 50 == 0 or i == total - 1:
                print(f"  Progression: {i+1}/{total} | Cache: {cached_count} | API: {api_calls_count}")
        
        # Forcer la sauvegarde à la fin
        self.cache_manager.force_save()
        
        print(f"✅ Batch terminé | Cache hits: {cached_count} | API calls: {api_calls_count}")
        
        return results
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques complètes du cache."""
        cache_stats = self.cache_manager.get_stats()
        cache_stats.update({
            'session_api_calls': self.session_api_calls,
            'session_cache_hits': self.session_cache_hits,
            'estimated_savings': self.session_cache_hits * 0.0025  # $0.0025 per call
        })
        return cache_stats
    
    def clear_cache(self):
        """Vide complètement le cache."""
        self.cache_manager.clear()
    
    def export_cache(self, filepath: str):
        """Exporte le cache vers un fichier."""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.cache_manager.cache, f, indent=2, default=str, ensure_ascii=False)

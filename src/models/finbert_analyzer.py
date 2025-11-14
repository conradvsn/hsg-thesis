"""Analyseur FinBERT pour l'analyse de sentiment financier."""

import logging
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

class FinBERTAnalyzer:
    """Analyseur utilisant FinBERT pour l'analyse de sentiment financier."""
    
    def __init__(self, model_name: str = "ProsusAI/finbert"):
        """
        Initialise l'analyseur FinBERT.
        
        Args:
            model_name: Nom du modèle FinBERT à utiliser
        """
        self.logger = logging.getLogger(__name__)
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Mapping des labels FinBERT vers notre format
        self.label_mapping = {
            'positive': 'positive',
            'negative': 'negative',
            'neutral': 'neutral',
            'POSITIVE': 'positive',
            'NEGATIVE': 'negative', 
            'NEUTRAL': 'neutral'
        }
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialise le modèle FinBERT."""
        try:
            self.logger.info(f"🤖 Initialisation FinBERT: {self.model_name}")
            
            # Charger tokenizer et modèle
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            
            # Créer pipeline d'analyse de sentiment
            self.pipeline = pipeline(
                "sentiment-analysis",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                return_all_scores=True
            )
            
            self.logger.info(f"✅ FinBERT initialisé sur {self.device}")
            
        except Exception as e:
            self.logger.error(f"❌ Erreur initialisation FinBERT: {e}")
            self.pipeline = None
    
    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyse le sentiment d'un texte avec FinBERT.
        
        Args:
            text: Texte à analyser
            
        Returns:
            Dict contenant sentiment, confidence et scores détaillés
        """
        if self.pipeline is None:
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'scores': {},
                'error': 'FinBERT not initialized'
            }
        
        try:
            # Nettoyer et tronquer le texte si nécessaire
            cleaned_text = self._preprocess_text(text)
            
            # Analyse avec FinBERT
            results = self.pipeline(cleaned_text)
            
            # Traiter les résultats
            scores = {}
            max_score = 0.0
            predicted_sentiment = 'neutral'
            
            for result in results[0]:  # results[0] car return_all_scores=True
                label = result['label']
                score = result['score']
                
                # Normaliser le label
                normalized_label = self.label_mapping.get(label.lower(), 'neutral')
                scores[normalized_label] = score
                
                if score > max_score:
                    max_score = score
                    predicted_sentiment = normalized_label
            
            return {
                'sentiment': predicted_sentiment,
                'confidence': max_score,
                'scores': scores,
                'model': 'finbert',
                'raw_results': results[0]
            }
            
        except Exception as e:
            self.logger.error(f"❌ Erreur analyse FinBERT: {e}")
            return {
                'sentiment': 'neutral',
                'confidence': 0.0,
                'scores': {},
                'error': str(e)
            }
    
    def _preprocess_text(self, text: str) -> str:
        """Préprocesse le texte pour FinBERT."""
        if not text or pd.isna(text):
            return ""
        
        # Convertir en string et nettoyer
        text = str(text).strip()
        
        # Tronquer si trop long (FinBERT limite à 512 tokens)
        if len(text) > 400:  # Marge de sécurité
            text = text[:400] + "..."
        
        return text
    
    def analyze_batch(self, texts: List[str], batch_size: int = 32) -> List[Dict[str, Any]]:
        """
        Analyse un batch de textes de manière optimisée.
        
        Args:
            texts: Liste des textes à analyser
            batch_size: Taille des batchs pour traitement
            
        Returns:
            Liste des résultats d'analyse
        """
        if self.pipeline is None:
            return [{'sentiment': 'neutral', 'confidence': 0.0, 'error': 'Model not initialized'}] * len(texts)
        
        results = []
        
        try:
            # Traiter par batchs
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                cleaned_batch = [self._preprocess_text(text) for text in batch]
                
                # Analyse du batch
                batch_results = self.pipeline(cleaned_batch)
                
                # Traiter les résultats du batch
                for j, raw_result in enumerate(batch_results):
                    scores = {}
                    max_score = 0.0
                    predicted_sentiment = 'neutral'
                    
                    for result in raw_result:
                        label = result['label']
                        score = result['score']
                        
                        normalized_label = self.label_mapping.get(label.lower(), 'neutral')
                        scores[normalized_label] = score
                        
                        if score > max_score:
                            max_score = score
                            predicted_sentiment = normalized_label
                    
                    results.append({
                        'sentiment': predicted_sentiment,
                        'confidence': max_score,
                        'scores': scores,
                        'model': 'finbert'
                    })
                
                # Log progression
                if i % 100 == 0:
                    self.logger.info(f"FinBERT: {i + len(batch)}/{len(texts)} textes traités")
        
        except Exception as e:
            self.logger.error(f"❌ Erreur batch FinBERT: {e}")
            # Compléter avec des résultats par défaut si erreur
            while len(results) < len(texts):
                results.append({
                    'sentiment': 'neutral',
                    'confidence': 0.0,
                    'error': str(e)
                })
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Retourne les informations sur le modèle."""
        return {
            'name': 'FinBERT',
            'model_name': self.model_name,
            'type': 'transformer',
            'device': self.device,
            'initialized': self.pipeline is not None,
            'supports_confidence': True,
            'supports_batch': True
        }
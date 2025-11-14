"""Analyseurs basés sur des lexiques financiers - Version améliorée."""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Set
from abc import ABC, abstractmethod
import logging
from pathlib import Path

class BaseLexiconAnalyzer(ABC):
    """Classe de base pour les analyseurs lexicaux."""
    
    @abstractmethod
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyse le sentiment d'un texte."""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Retourne le nom de l'analyseur."""
        pass
    
    def _score_to_sentiment(self, score: float, threshold: float = 0.05) -> str:
        """Convertit le score numérique en label de sentiment."""
        if score > threshold:
            return 'positive'
        elif score < -threshold:
            return 'negative'
        else:
            return 'neutral'

class LoughranMcDonaldAnalyzer(BaseLexiconAnalyzer):
    """Analyseur basé sur le lexique Loughran-McDonald - Version complète."""
        
    def __init__(self, lexicon_path: str):
        self.logger = logging.getLogger(__name__)
        
        # AMÉLIORATION : Essayer plusieurs chemins possibles
        possible_paths = [
            Path(lexicon_path),  # Chemin original
            Path("data/raw") / Path(lexicon_path).name,  # data/raw + filename
            Path("data") / Path(lexicon_path).name,      # data + filename
            Path.cwd() / "data" / "raw" / Path(lexicon_path).name  # Chemin absolu
        ]
        
        self.lexicon_path = None
        for path in possible_paths:
            if path.exists():
                self.lexicon_path = path
                self.logger.info(f"✅ Fichier Loughran-McDonald trouvé: {path}")
                break
        
        if not self.lexicon_path:
            error_msg = f"Fichier Loughran-McDonald introuvable. Chemins testés:\n"
            for path in possible_paths:
                error_msg += f"  - {path} {'✅' if path.exists() else '❌'}\n"
            self.logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        # Dictionnaires pour toutes les catégories LM
        self.positive_words = set()
        self.negative_words = set()
        self.uncertainty_words = set()
        self.litigious_words = set()
        self.strong_modal_words = set()
        self.weak_modal_words = set()
        
        # Charger le lexique
        self._load_lexicon()
        
        # Vérification
        if not (self.positive_words or self.negative_words):
            raise ValueError(f"Impossible de charger le lexique depuis {self.lexicon_path}")
        
        self.logger.info(f"Lexique LM chargé: {len(self.positive_words)} positifs, "
                        f"{len(self.negative_words)} négatifs, "
                        f"{len(self.uncertainty_words)} incertitude")


    def _load_lexicon(self):
        """Charge le lexique Loughran-McDonald depuis le fichier Excel."""
        try:
            # Lire le fichier Excel
            if self.lexicon_path.suffix.lower() == '.xlsx':
                df = pd.read_excel(self.lexicon_path)
            else:
                # Essayer CSV avec différents séparateurs
                for sep in [',', '\t', ';']:
                    try:
                        df = pd.read_csv(self.lexicon_path, sep=sep)
                        break
                    except:
                        continue
                else:
                    raise ValueError("Format de fichier non supporté")
            
            self.logger.info(f"Fichier LM lu. Colonnes: {df.columns.tolist()}")
            self.logger.info(f"Forme: {df.shape}")
            
            # Extraction selon la structure standard LM
            self._extract_lm_categories(df)
            
        except Exception as e:
            self.logger.error(f"Erreur chargement Loughran-McDonald: {e}")
            raise
    
    def _extract_lm_categories(self, df: pd.DataFrame):
        """Extrait toutes les catégories du lexique LM."""
        
        # Mapping des colonnes possibles
        column_mappings = {
            'word': ['Word', 'word', 'term', 'Term'],
            'positive': ['Positive', 'positive', 'pos', 'Pos'],
            'negative': ['Negative', 'negative', 'neg', 'Neg'],
            'uncertainty': ['Uncertainty', 'uncertainty', 'uncertain'],
            'litigious': ['Litigious', 'litigious', 'legal'],
            'strong_modal': ['Strong_Modal', 'strong_modal', 'StrongModal'],
            'weak_modal': ['Weak_Modal', 'weak_modal', 'WeakModal']
        }
        
        # Trouver les colonnes réelles
        actual_columns = {}
        for category, possible_names in column_mappings.items():
            for name in possible_names:
                if name in df.columns:
                    actual_columns[category] = name
                    break
        
        if 'word' not in actual_columns:
            raise ValueError("Impossible de trouver la colonne des mots")
        
        word_col = actual_columns['word']
        
        # Extraire chaque catégorie
        self._extract_category(df, word_col, actual_columns.get('positive'),
                              self.positive_words, 'positive')
        self._extract_category(df, word_col, actual_columns.get('negative'),
                              self.negative_words, 'negative')
        self._extract_category(df, word_col, actual_columns.get('uncertainty'),
                              self.uncertainty_words, 'uncertainty')
        self._extract_category(df, word_col, actual_columns.get('litigious'),
                              self.litigious_words, 'litigious')
        self._extract_category(df, word_col, actual_columns.get('strong_modal'),
                              self.strong_modal_words, 'strong_modal')
        self._extract_category(df, word_col, actual_columns.get('weak_modal'),
                              self.weak_modal_words, 'weak_modal')
    
    def _extract_category(self, df: pd.DataFrame, word_col: str,
                         category_col: str, target_set: set, category_name: str):
        """Extrait une catégorie spécifique de mots."""
        
        if not category_col or category_col not in df.columns:
            self.logger.warning(f"Colonne {category_name} non trouvée")
            return
        
        try:
            # Filtrer les lignes où la catégorie est marquée (>0 ou True)
            mask = (df[category_col].notna()) & (df[category_col] != 0)
            
            if mask.any():
                words = df[mask][word_col].astype(str).str.lower().str.strip()
                # Nettoyer les mots (enlever caractères spéciaux du format LM)
                cleaned_words = words.str.replace(r'[^a-zA-Z]', '', regex=True)
                target_set.update(cleaned_words[cleaned_words.str.len() > 0])
                
            self.logger.debug(f"Catégorie {category_name}: {len(target_set)} mots")
            
        except Exception as e:
            self.logger.error(f"Erreur extraction {category_name}: {e}")
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyse complète avec toutes les dimensions LM."""
        
        words = str(text).lower().split()
        total_words = len(words)
        
        if total_words == 0:
            return self._empty_scores()
        
        # Compter dans chaque catégorie
        pos_count = sum(1 for word in words if word in self.positive_words)
        neg_count = sum(1 for word in words if word in self.negative_words)
        unc_count = sum(1 for word in words if word in self.uncertainty_words)
        lit_count = sum(1 for word in words if word in self.litigious_words)
        strong_count = sum(1 for word in words if word in self.strong_modal_words)
        weak_count = sum(1 for word in words if word in self.weak_modal_words)
        
        # Calculer les scores normalisés
        pos_score = pos_count / total_words
        neg_score = neg_count / total_words
        unc_score = unc_count / total_words
        lit_score = lit_count / total_words
        strong_score = strong_count / total_words
        weak_score = weak_count / total_words
        
        # Score global de sentiment
        overall_score = pos_score - neg_score
        
        # Score d'incertitude combiné (incertitude + modal faible)
        uncertainty_combined = unc_score + weak_score
        
        # AJOUT : Conversion en label de sentiment
        sentiment_label = self._score_to_sentiment(overall_score)
        
        return {
            'positive': pos_score,
            'negative': neg_score,
            'uncertainty': unc_score,
            'litigious': lit_score,
            'strong_modal': strong_score,
            'weak_modal': weak_score,
            'overall': overall_score,
            'uncertainty_combined': uncertainty_combined,
            'pos_count': pos_count,
            'neg_count': neg_count,
            'total_words': total_words,
            'sentiment': sentiment_label,        # ← CLÉE AJOUTÉE
            'confidence': abs(overall_score)     # ← BONUS AJOUTÉ
        }
    
    def _empty_scores(self) -> Dict[str, float]:
        """Retourne des scores vides."""
        return {
            'positive': 0.0,
            'negative': 0.0, 
            'uncertainty': 0.0,
            'litigious': 0.0,
            'strong_modal': 0.0,
            'weak_modal': 0.0,
            'overall': 0.0,
            'uncertainty_combined': 0.0,
            'pos_count': 0,
            'neg_count': 0,
            'total_words': 0,
            'sentiment': 'neutral',             # ← CLÉE AJOUTÉE
            'confidence': 0.0                   # ← BONUS AJOUTÉ
        }
    
    def get_name(self) -> str:
        return "Loughran-McDonald"
    
    def get_detailed_analysis(self, text: str) -> Dict[str, Any]:
        """Analyse détaillée avec mots matchés."""
        
        words = str(text).lower().split()
        
        matched_words = {
            'positive': [w for w in words if w in self.positive_words],
            'negative': [w for w in words if w in self.negative_words],
            'uncertainty': [w for w in words if w in self.uncertainty_words],
            'litigious': [w for w in words if w in self.litigious_words],
            'strong_modal': [w for w in words if w in self.strong_modal_words],
            'weak_modal': [w for w in words if w in self.weak_modal_words]
        }
        
        scores = self.analyze_sentiment(text)
        
        return {
            'scores': scores,
            'matched_words': matched_words,
            'total_sentiment_words': sum(len(words) for words in matched_words.values()),
            'sentiment_word_density': sum(len(words) for words in matched_words.values()) / len(words) if words else 0
        }
    
    def get_lexicon_stats(self) -> Dict[str, int]:
        """Statistiques du lexique chargé."""
        return {
            'positive_words': len(self.positive_words),
            'negative_words': len(self.negative_words),
            'uncertainty_words': len(self.uncertainty_words),
            'litigious_words': len(self.litigious_words),
            'strong_modal_words': len(self.strong_modal_words),
            'weak_modal_words': len(self.weak_modal_words),
            'total_words': (len(self.positive_words) + len(self.negative_words) +
                          len(self.uncertainty_words) + len(self.litigious_words) +
                         len(self.strong_modal_words) + len(self.weak_modal_words))
        }

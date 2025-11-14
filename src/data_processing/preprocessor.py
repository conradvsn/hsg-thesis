"""Module de préprocessement des données financières."""

import pandas as pd
import numpy as np
import re
from typing import Tuple, Dict, Any
import logging
from sklearn.model_selection import train_test_split

from ..config.settings import config

class FinancialTextPreprocessor:
    """Préprocesseur spécialisé pour les textes financiers."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.financial_terms = self._load_financial_terms()
    
    def _load_financial_terms(self) -> set:
        """Charge les termes financiers à préserver."""
        return {
            'revenue', 'profit', 'loss', 'earnings', 'ebitda',
            'portfolio', 'investment', 'roi', 'dividend',
            'volatility', 'liquidity', 'market', 'stock'
        }
    
    def clean_text(self, text: str) -> str:
        """Nettoie le texte en préservant les termes financiers."""
        if pd.isna(text):
            return ""
        
        # Conversion en minuscules
        text = str(text).lower()
        
        # Préserver les pourcentages et montants
        text = re.sub(r'(\d+)%', r'\1 percent', text)
        text = re.sub(r'\$(\d+)', r'\1 dollars', text)
        
        # Nettoyer la ponctuation sauf celle importante
        text = re.sub(r'[^\w\s\.\!\?]', ' ', text)
        
        # Normaliser les espaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    def load_and_preprocess_data(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Charge et préprocesse le dataset principal."""
        
        # Chargement des données avec gestion d'encodage
        data_path = config.RAW_DATA_DIR / config.FINANCE_PHRASE_BANK
        
        # Essai de différents encodages (iso-8859-1 en premier car détecté par file command)
        encodings_to_try = ['iso-8859-1', 'latin-1', 'utf-8', 'cp1252']
        df = None
        
        for encoding in encodings_to_try:
            try:
                self.logger.info(f"Tentative de lecture avec encodage: {encoding}")
                # Lecture avec gestion des terminateurs CR et sans headers
                df = pd.read_csv(data_path, encoding=encoding, header=None, lineterminator='\r')
                self.logger.info(f"✅ Fichier lu avec succès avec l'encodage: {encoding}")
                break
            except UnicodeDecodeError:
                self.logger.warning(f"❌ Échec avec l'encodage: {encoding}")
                continue
            except Exception as e:
                self.logger.warning(f"❌ Erreur avec l'encodage {encoding}: {str(e)}")
                # Essayer sans lineterminator spécifique
                try:
                    df = pd.read_csv(data_path, encoding=encoding, header=None)
                    self.logger.info(f"✅ Fichier lu avec succès avec l'encodage: {encoding} (sans lineterminator)")
                    break
                except Exception as e2:
                    self.logger.warning(f"❌ Erreur même sans lineterminator {encoding}: {str(e2)}")
                    continue
        
        if df is None:
            raise ValueError("Impossible de lire le fichier CSV avec tous les encodages testés")
        
        self.logger.info(f"Dataset chargé: {len(df)} échantillons")
        self.logger.info(f"Nombre de colonnes: {len(df.columns)}")
        self.logger.info(f"Aperçu des premières lignes:")
        self.logger.info(f"{df.head(3)}")
        
        # Assignation des noms de colonnes selon le format FinancePhraseBank
        # Format typique: [sentiment, text]
        if len(df.columns) == 2:
            df.columns = ['sentiment', 'text']
            self.logger.info("✅ Colonnes assignées: sentiment, text")
        elif len(df.columns) == 3:
            # Parfois il y a une colonne d'ID
            df.columns = ['id', 'sentiment', 'text']
            df = df[['sentiment', 'text']]  # Garder seulement sentiment et text
            self.logger.info("✅ Colonnes assignées: id, sentiment, text (id supprimé)")
        else:
            # Heuristique : la dernière colonne est le texte, l'avant-dernière le sentiment
            if len(df.columns) >= 2:
                # Créer un nouveau DataFrame avec les bonnes colonnes
                df_new = pd.DataFrame()
                df_new['sentiment'] = df.iloc[:, -2]  # Avant-dernière colonne
                df_new['text'] = df.iloc[:, -1]       # Dernière colonne
                df = df_new
                self.logger.info(f"✅ Heuristique appliquée: avant-dernière colonne = sentiment, dernière = text")
            else:
                raise ValueError(f"Format de fichier non reconnu: {len(df.columns)} colonnes")
        
        # Vérifier les valeurs de sentiment
        unique_sentiments = df['sentiment'].unique()
        self.logger.info(f"Valeurs de sentiment uniques: {unique_sentiments}")
        
        # Normaliser les sentiments si nécessaire
        sentiment_mapping = {}
        for val in unique_sentiments:
            val_str = str(val).lower().strip()
            if val_str in ['positive', 'pos', '1', 'bullish']:
                sentiment_mapping[val] = 'positive'
            elif val_str in ['negative', 'neg', '-1', 'bearish']:
                sentiment_mapping[val] = 'negative'
            elif val_str in ['neutral', 'neu', '0']:
                sentiment_mapping[val] = 'neutral'
            else:
                # Garder la valeur originale si elle est déjà dans un format correct
                sentiment_mapping[val] = val_str
        
        df['sentiment'] = df['sentiment'].map(sentiment_mapping)
        self.logger.info(f"Sentiments après normalisation: {df['sentiment'].unique()}")
        
        # Vérifier qu'on a bien des données textuelles
        if df['text'].dtype != 'object':
            self.logger.warning("La colonne 'text' ne semble pas contenir du texte")
        
        # Statistiques initiales
        initial_stats = {
            'total_samples': len(df),
            'sentiment_distribution': df['sentiment'].value_counts().to_dict(),
            'class_balance': df['sentiment'].value_counts(normalize=True).to_dict()
        }
        
        # Nettoyage
        df['text_cleaned'] = df['text'].apply(self.clean_text)
        
        # Filtrage des textes trop courts
        df = df[df['text_cleaned'].str.len() >= 10]
        
        # Statistiques finales
        final_stats = {
            'final_samples': len(df),
            'removed_samples': initial_stats['total_samples'] - len(df),
            'final_distribution': df['sentiment'].value_counts().to_dict()
        }
        
        metadata = {
            'initial_stats': initial_stats,
            'final_stats': final_stats,
            'preprocessing_steps': [
                'header_detection',
                'column_assignment',
                'sentiment_normalization', 
                'text_cleaning',
                'percentage_normalization',
                'currency_normalization',
                'short_text_filtering'
            ]
        }
        
        return df, metadata


    
    def create_train_test_split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Crée un split stratifié train/test."""
        
        train_df, test_df = train_test_split(
            df,
            test_size=config.TEST_SIZE,
            stratify=df['sentiment'],
            random_state=config.RANDOM_STATE
        )
        
        self.logger.info(f"Split créé - Train: {len(train_df)}, Test: {len(test_df)}")
        
        return train_df, test_df

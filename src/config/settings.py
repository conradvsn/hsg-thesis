"""Configuration centralisée pour l'analyse de sentiment financier."""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

@dataclass
class ThesisConfig:
    """Configuration principale de la thèse."""
    
    # Chemins de données
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    RESULTS_DIR: Path = BASE_DIR / "results"
    
    # Dataset principal
    FINANCE_PHRASE_BANK: str = "FinancePhraseBank-v1.0.csv"
    
    # Configuration modèles
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
    # Paramètres d'analyse
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    CONFIDENCE_THRESHOLDS: List[float] = (0.5, 0.6, 0.7, 0.8, 0.9)
    
    # Lexiques
    LOUGHRAN_MCDONALD_PATH: str = "LoughranMcDonald_MasterDictionary.xlsx"
    HARVARD_IV4_PATH: str = "Harvard_IV4_Dictionary.xlsx"  # ← AJOUTER CETTE LIGNE
    
    # Configuration pysentiment2
    USE_PYSENTIMENT_HARVARD: bool = True
    USE_PYSENTIMENT_LM: bool = True
    
    def __post_init__(self):
        """Créer les répertoires nécessaires."""
        for directory in [self.DATA_DIR, self.PROCESSED_DATA_DIR, self.RESULTS_DIR]:
            directory.mkdir(exist_ok=True, parents=True)
        if not self.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set. Please add it to the .env file at the "
                "project root or export it in your environment."
            )


config = ThesisConfig()

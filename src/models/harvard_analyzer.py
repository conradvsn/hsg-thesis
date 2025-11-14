"""Analyseur basé sur pysentiment2 pour Harvard IV-4 et autres lexiques."""
import logging
from typing import Dict, List, Any
from .lexicon_analyzer import BaseLexiconAnalyzer

try:
    import pysentiment2 as ps
    PYSENTIMENT_AVAILABLE = True
except ImportError:
    PYSENTIMENT_AVAILABLE = False
    logging.warning("pysentiment2 non disponible. Installez-le avec: pip install pysentiment2")

class PysentimentAnalyzer(BaseLexiconAnalyzer):
    """Analyseur utilisant pysentiment2 avec multiple lexiques."""
    
    def __init__(self, lexicon_type: str = "hiv4"):
        """
        Initialise l'analyseur pysentiment2.
        
        Args:
            lexicon_type: Type de lexique à utiliser
                - "hiv4": Harvard IV-4 General Inquirer
                - "lm": Loughran McDonald (si disponible dans pysentiment2)
        """
        self.logger = logging.getLogger(__name__)
        self.lexicon_type = lexicon_type
        
        if not PYSENTIMENT_AVAILABLE:
            raise ImportError("pysentiment2 n'est pas installé. Utilisez: pip install pysentiment2")
        
        # Initialiser l'analyseur selon le type
        try:
            if lexicon_type.lower() == "hiv4":
                self.analyzer = ps.HIV4()
                self.name = "Harvard-IV4-Pysentiment"
                self.logger.info("Analyseur Harvard IV-4 initialisé avec pysentiment2")
                
            elif lexicon_type.lower() == "lm":
                self.analyzer = ps.LM()
                self.name = "Loughran-McDonald-Pysentiment"
                self.logger.info("Analyseur Loughran-McDonald initialisé avec pysentiment2")
                
            else:
                raise ValueError(f"Type de lexique non supporté: {lexicon_type}")
                
        except Exception as e:
            self.logger.error(f"Erreur initialisation pysentiment2: {e}")
            raise
        
        # Tester l'analyseur
        self._test_analyzer()
    
    def _test_analyzer(self):
        """Test rapide de l'analyseur."""
        try:
            test_result = self.analyzer.get_score(['good', 'profit'])
            self.logger.info(f"Test pysentiment2 réussi: {test_result}")
        except Exception as e:
            self.logger.warning(f"Test pysentiment2 échoué: {e}")
    
    def _score_to_sentiment(self, score: float, threshold: float = 0.05) -> str:
        """Convertit le score numérique en label de sentiment."""
        if score > threshold:
            return 'positive'
        elif score < -threshold:
            return 'negative'
        else:
            return 'neutral'
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyse le sentiment avec pysentiment2."""
        
        if not text or not text.strip():
            return self._empty_scores()
        
        try:
            # Tokenisation simple
            tokens = str(text).lower().split()
            
            # Analyse avec pysentiment2
            scores = self.analyzer.get_score(tokens)
            
            # Extraction des scores
            positive = scores.get('Positive', 0)
            negative = scores.get('Negative', 0)
            
            # Normalisation par le nombre de mots
            total_words = len(tokens)
            if total_words > 0:
                pos_score = positive / total_words
                neg_score = negative / total_words
            else:
                pos_score = neg_score = 0.0
            
            overall_score = pos_score - neg_score
            
            # AJOUT : Conversion en label de sentiment
            sentiment_label = self._score_to_sentiment(overall_score)
            
            result = {
                'positive': float(pos_score),
                'negative': float(neg_score),
                'overall': float(overall_score),
                'pos_count': int(positive),
                'neg_count': int(negative),
                'total_words': total_words,
                'sentiment': sentiment_label,        # ← CLÉE AJOUTÉE
                'confidence': abs(overall_score)     # ← BONUS AJOUTÉ
            }
            
            # Ajouter des scores supplémentaires si disponibles
            if 'Uncertainty' in scores:
                uncertainty = scores['Uncertainty']
                result['uncertainty'] = float(uncertainty / total_words if total_words > 0 else 0)
                result['uncertainty_count'] = int(uncertainty)
            
            if 'Litigious' in scores:
                litigious = scores['Litigious']
                result['litigious'] = float(litigious / total_words if total_words > 0 else 0)
                result['litigious_count'] = int(litigious)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Erreur analyse pysentiment2: {e}")
            return self._empty_scores()
    
    def _empty_scores(self) -> Dict[str, float]:
        """Retourne des scores vides."""
        return {
            'positive': 0.0,
            'negative': 0.0,
            'overall': 0.0,
            'pos_count': 0,
            'neg_count': 0,
            'total_words': 0,
            'sentiment': 'neutral',             # ← CLÉE AJOUTÉE
            'confidence': 0.0                   # ← BONUS AJOUTÉ
        }
    
    def get_name(self) -> str:
        return self.name
    
    def get_detailed_analysis(self, text: str) -> Dict[str, Any]:
        """Analyse détaillée avec pysentiment2."""
        
        tokens = str(text).lower().split()
        
        try:
            # Obtenir les scores détaillés
            scores = self.analyzer.get_score(tokens)
            basic_scores = self.analyze_sentiment(text)
            
            # Identifier les mots contributeurs (si la méthode existe)
            contributing_words = {}
            if hasattr(self.analyzer, 'get_words'):
                try:
                    word_analysis = self.analyzer.get_words(tokens)
                    contributing_words = word_analysis
                except:
                    # Méthode non disponible, continuer sans
                    pass
            
            return {
                'scores': basic_scores,
                'raw_scores': scores,
                'contributing_words': contributing_words,
                'total_tokens': len(tokens),
                'lexicon_type': self.lexicon_type
            }
            
        except Exception as e:
            self.logger.error(f"Erreur analyse détaillée: {e}")
            return {
                'scores': self.analyze_sentiment(text),
                'error': str(e)
            }
    
    def get_lexicon_stats(self) -> Dict[str, Any]:
        """Statistiques du lexique pysentiment2."""
        return {
            'lexicon_type': self.lexicon_type,
            'analyzer_name': self.name,
            'pysentiment2_version': ps.__version__ if hasattr(ps, '__version__') else 'unknown'
        }

# Alias pour compatibilité
class HarvardIV4Analyzer(PysentimentAnalyzer):
    """Analyseur Harvard IV-4 utilisant pysentiment2."""
    
    def __init__(self, harvard_lexicon_path: str = None):
        # Ignorer le paramètre path car on utilise pysentiment2
        if harvard_lexicon_path:
            logging.getLogger(__name__).info(
                f"Paramètre harvard_lexicon_path ignoré, utilisation de pysentiment2"
            )
        
        super().__init__(lexicon_type="hiv4")

class LoughranMcDonaldPysentimentAnalyzer(PysentimentAnalyzer):
    """Analyseur Loughran-McDonald utilisant pysentiment2."""
    
    def __init__(self):
        super().__init__(lexicon_type="lm")

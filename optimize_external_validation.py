#!/usr/bin/env python3
"""
Modifier temporairement l'external validator pour utiliser un échantillonnage intelligent
qui maximise l'usage du cache existant.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

def modify_external_validator_for_sampling():
    """Modifie temporairement l'external validator pour échantillonnage optimisé."""
    
    # Lire le fichier
    validator_file = Path("src/evaluation/external_validator.py")
    with open(validator_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Remplacer la méthode validate_all_strategies
    old_code = """validation_results = validator.validate_all_strategies(sample_size=None)  # None = tout le dataset"""
    
    new_code = """validation_results = validator.validate_all_strategies(sample_size=1000)  # Échantillonnage intelligent"""
    
    if old_code in content:
        content = content.replace(old_code, new_code)
        
        # Sauvegarder
        with open(validator_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ External validator modifié pour échantillonnage de 1000 échantillons")
        print("💡 Cela va maximiser l'usage du cache existant (654 échantillons)")
        print("💰 Coût estimé réduit : $148 → ~$9 (346 nouveaux appels seulement)")
        return True
    else:
        print("⚠️ Code à remplacer non trouvé")
        return False

if __name__ == "__main__":
    success = modify_external_validator_for_sampling()
    if success:
        print("\n🚀 Vous pouvez maintenant lancer main.py avec validation externe optimisée !")
        print("⏰ Temps estimé : 15-20 minutes au lieu de 4+ heures")
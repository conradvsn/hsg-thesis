#!/usr/bin/env python3
"""
Configuration temporaire pour ChatGPT
Remplace par ta vraie clé API OpenAI
"""

import os

def setup_chatgpt_api():
    """Configure temporairement l'API ChatGPT pour les tests."""
    
    # Vérifie si une clé existe déjà
    existing_key = os.getenv('OPENAI_API_KEY')
    if existing_key and len(existing_key) > 10:
        print(f"✅ Clé API ChatGPT déjà configurée: {existing_key[:10]}...")
        return True
    
    print("⚠️ Pas de clé API ChatGPT configurée.")
    print("Pour tester ChatGPT, exporte ta clé API avec :")
    print("export OPENAI_API_KEY='ta-cle-api-ici'")
    print("Ou ajoute-la dans ton fichier .env")
    
    return False

if __name__ == "__main__":
    setup_chatgpt_api()
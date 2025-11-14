#!/usr/bin/env python3
"""Script pour lancer seulement la validation externe."""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from main import ComprehensiveThesisOrchestrator

def main():
    """Lance seulement la validation externe."""
    orchestrator = ComprehensiveThesisOrchestrator()
    orchestrator._run_external_validation_phase(sample_size=100)  # 100 échantillons pour test rapide

if __name__ == "__main__":
    main()

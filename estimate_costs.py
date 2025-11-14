#!/usr/bin/env python3
"""Estimation des coûts pour validation externe."""

sample_sizes = [200, 500, 1000, 5843]
cost_per_text = 0.0051  # Coût moyen par texte ChatGPT

print("🎯 ESTIMATION DES COÛTS (validation externe avec vrais labels FiQA):")
print("=" * 60)
for size in sample_sizes:
    total_cost = size * cost_per_text
    print(f"📊 {size:>5} textes: ${total_cost:>6.2f} (ChatGPT seulement)")
    if size == 5843:
        print("   └─ Dataset complet FiQA (recommandé pour publication)")
    elif size >= 500:
        print("   └─ Échantillon robuste (statistiquement valide)")
    else:
        print("   └─ Test rapide")
print("=" * 60)
print("💡 Recommandation: 500-1000 textes = bon compromis coût/qualité")
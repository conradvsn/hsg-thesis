#!/usr/bin/env python3
"""
Compute sentiment distribution (counts + percentages) for train, test and combined dataset.
"""

import json
from pathlib import Path

import pandas as pd


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} n'existe pas")
    return pd.read_csv(path)


def compute_distribution(df: pd.DataFrame) -> dict:
    counts = df['sentiment'].value_counts()
    total = counts.sum()
    percentages = (counts / total * 100).round(2)

    return {
        'total': int(total),
        'counts': counts.to_dict(),
        'percentages': percentages.to_dict()
    }


def main():
    train_path = Path("data/processed/train_data.csv")
    test_path = Path("data/processed/test_data.csv")

    train_df = load_csv(train_path)
    test_df = load_csv(test_path)

    train_stats = compute_distribution(train_df)
    test_stats = compute_distribution(test_df)

    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    combined_stats = compute_distribution(combined_df)

    results = {
        'train': train_stats,
        'test': test_stats,
        'combined': combined_stats
    }

    output_path = Path("results/corpus_distribution.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    for split, stats in results.items():
        print(f"\n=== {split.upper()} ===")
        print(f"Total: {stats['total']}")
        for sentiment, count in stats['counts'].items():
            pct = stats['percentages'].get(sentiment, 0.0)
            print(f"  {sentiment:<8}: {count:>4} ({pct:.2f}%)")

    print(f"\n✅ Résultats sauvegardés dans: {output_path}")


if __name__ == "__main__":
    main()


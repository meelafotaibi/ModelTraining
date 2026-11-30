
import pandas as pd
from pathlib import Path

base = Path("data/final_cleaned")

files = [
    "drift-engineered_final.csv",
    "drift-fasttext_final.csv",
]

excluded = {
    "target-class",
    "target",
    "target-class-name",
    "target-family",
    "@timestamp",
}

for filename in files:
    print("\n" + "=" * 90)
    print(filename)
    print("=" * 90)

    df = pd.read_csv(
        base / filename,
        nrows=50000,
        low_memory=False
    )

    for column in df.columns:
        if column in excluded:
            continue

        series = df[column]

        print(f"\nCOLUMN: {column}")
        print(f"TYPE: {series.dtype}")
        print(f"UNIQUE VALUES: {series.nunique(dropna=True)}")
        print(f"MISSING: {series.isna().mean():.2%}")

        examples = (
            series.dropna()
            .astype(str)
            .drop_duplicates()
            .head(5)
            .tolist()
        )

        print(f"EXAMPLES: {examples}")

print("\nSCHEMA AUDIT COMPLETED.")


import zipfile
import pandas as pd
from pathlib import Path

archive = Path(
    "data/extracted/JamilIsp-RADAR-cb0c4c2/dataset-drift.zip"
)

files = [
    "dataset-drift-engineered.csv",
    "dataset-drift-fasttext.csv",
    "dataset-drift-all.csv",
]

keywords = [
    "time", "date", "phase", "drift", "stage",
    "target", "class", "event"
]

with zipfile.ZipFile(archive, "r") as z:
    for filename in files:
        print("\n" + "=" * 80)
        print("FILE:", filename)

        sample = pd.read_csv(
            z.open(filename),
            nrows=5,
            low_memory=False
        )

        print("\nCOLUMNS:", len(sample.columns))

        print("\nALL COLUMN NAMES:")
        for i, col in enumerate(sample.columns, 1):
            print(f"{i}. {col}")

        selected = [
            col for col in sample.columns
            if any(word in col.lower() for word in keywords)
        ]

        print("\nIMPORTANT COLUMN SAMPLES:")
        for col in selected:
            print(f"\n{col}:")
            print(sample[col].to_list())

print("\nDRIFT STRUCTURE CHECK COMPLETED")


from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA = (
    ROOT
    / "data"
    / "extracted"
    / "JamilIsp-RADAR-cb0c4c2"
)

DATASETS = [
    ("drift-engineered", "dataset-drift.zip",
     "dataset-drift-engineered.csv"),

    ("drift-fasttext", "dataset-drift.zip",
     "dataset-drift-fasttext.csv"),

    ("drift-all", "dataset-drift.zip",
     "dataset-drift-all.csv"),

    ("imbalanced-5-fasttext", "dataset-imbalanced-5.zip",
     "dataset-imbalanced-5-fasttext.csv"),

    ("imbalanced-10-fasttext", "dataset-imbalanced-10.zip",
     "dataset-imbalanced-10-fasttext.csv"),
]

for name, zip_name, csv_name in DATASETS:

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    zip_path = DATA / zip_name

    with zipfile.ZipFile(zip_path) as archive:

        matches = [
            member for member in archive.namelist()
            if Path(member).name.lower() == csv_name.lower()
        ]

        if not matches:
            print("CSV NOT FOUND")
            continue

        with archive.open(matches[0]) as file:

            df = pd.read_csv(
                file,
                nrows=1000,
                low_memory=False
            )

    print("Sample shape:", df.shape)

    print("\nCOLUMN NAMES AND TYPES:")

    for col in df.columns:

        print(
            f"{col:<45} "
            f"{df[col].dtype}"
        )

    print("\nMISSING VALUES:")
    print(df.isna().sum().to_string())

    print("\nSAMPLE VALUES:")

    for col in df.columns:

        print(
            f"{col}: "
            f"{df[col].dropna().head(3).tolist()}"
        )

print("\nSCHEMA INSPECTION COMPLETED")

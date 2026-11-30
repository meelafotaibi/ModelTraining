
import zipfile
import json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
REPORT_DIR = ROOT / "reports" / "representation_inventory"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    (
        "dataset-drift.zip",
        "dataset-drift-all.csv",
    ),
    (
        "dataset-drift.zip",
        "dataset-drift-fasttext.csv",
    ),
    (
        "dataset-imbalanced-5.zip",
        "dataset-imbalanced-5-fasttext.csv",
    ),
    (
        "dataset-imbalanced-10.zip",
        "dataset-imbalanced-10-fasttext.csv",
    ),
]

results = []

for archive_name, member_name in FILES:
    print(f"\n{'=' * 65}")
    print(f"INSPECTING: {member_name}")
    print("=" * 65)

    archive_path = SOURCE / archive_name

    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(member_name) as csv_file:
            chunks = pd.read_csv(
                csv_file,
                chunksize=50000,
                low_memory=False
            )

            total_rows = 0
            missing_counts = None
            infinite_counts = {}
            class_counts = {}
            columns = None
            dtypes = None

            for chunk in chunks:
                total_rows += len(chunk)

                if columns is None:
                    columns = list(chunk.columns)
                    dtypes = {
                        col: str(dtype)
                        for col, dtype in chunk.dtypes.items()
                    }
                    missing_counts = pd.Series(
                        0, index=columns, dtype="int64"
                    )

                missing_counts += chunk.isna().sum()

                numeric = chunk.select_dtypes(
                    include=["number"]
                )

                for col in numeric.columns:
                    values = numeric[col].to_numpy()
                    count = int(
                        (~np.isfinite(values)).sum()
                    )
                    infinite_counts[col] = (
                        infinite_counts.get(col, 0) + count
                    )

                if "target-class" in chunk.columns:
                    counts = chunk["target-class"].value_counts(
                        dropna=False
                    )
                    for label, count in counts.items():
                        key = str(label)
                        class_counts[key] = (
                            class_counts.get(key, 0) + int(count)
                        )

    missing_report = {
        col: int(count)
        for col, count in missing_counts.items()
        if count > 0
    }

    infinite_report = {
        col: count
        for col, count in infinite_counts.items()
        if count > 0
    }

    result = {
        "file": member_name,
        "archive": archive_name,
        "rows": total_rows,
        "columns_count": len(columns),
        "columns": columns,
        "dtypes": dtypes,
        "missing_values": missing_report,
        "non_finite_values": infinite_report,
        "target_class_counts": class_counts,
    }

    results.append(result)

    print(f"Rows: {total_rows:,}")
    print(f"Columns: {len(columns)}")
    print(f"Missing columns: {len(missing_report)}")
    print(f"Non-finite columns: {len(infinite_report)}")
    print(f"Target distribution: {class_counts}")
    print("\nColumn names:")
    for col in columns:
        print(f" - {col}")

report_path = REPORT_DIR / "representation_inventory.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("\n" + "=" * 65)
print("INVENTORY COMPLETED")
print(f"Report saved to: {report_path}")
print("=" * 65)

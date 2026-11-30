
from pathlib import Path
import zipfile
import json
import pandas as pd
import numpy as np

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    ROOT
    / "data"
    / "extracted"
    / "JamilIsp-RADAR-cb0c4c2"
)

REPORT_DIR = ROOT / "reports" / "raw_data_profile"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000

FILES_TO_PROFILE = [
    {
        "archive": "dataset-drift.zip",
        "csv": "dataset-drift-all.csv",
    },
    {
        "archive": "dataset-drift.zip",
        "csv": "dataset-drift-fasttext.csv",
    },
    {
        "archive": "dataset-imbalanced-5.zip",
        "csv": "dataset-imbalanced-5-fasttext.csv",
    },
    {
        "archive": "dataset-imbalanced-10.zip",
        "csv": "dataset-imbalanced-10-fasttext.csv",
    },
]


# ============================================================
# HELPERS
# ============================================================

def json_safe(value):
    """Convert pandas and NumPy values into JSON-safe values."""
    if pd.isna(value):
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    return str(value)


def profile_file(archive_name, csv_name):
    archive_path = DATASET_ROOT / archive_name

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Archive not found: {archive_path}"
        )

    print("\n" + "=" * 70)
    print(f"PROFILE: {csv_name}")
    print("=" * 70)

    column_info = {}
    target_counts = {}
    target_name_counts = {}

    total_rows = 0
    columns = None

    timestamp_total = 0
    timestamp_invalid = 0

    with zipfile.ZipFile(archive_path, "r") as archive:

        if csv_name not in archive.namelist():
            raise FileNotFoundError(
                f"{csv_name} not found inside {archive_name}"
            )

        with archive.open(csv_name) as csv_file:

            reader = pd.read_csv(
                csv_file,
                chunksize=CHUNK_SIZE,
                low_memory=False,
                encoding="utf-8",
            )

            for chunk_number, chunk in enumerate(reader, start=1):

                total_rows += len(chunk)

                if columns is None:
                    columns = list(chunk.columns)

                for col in chunk.columns:

                    series = chunk[col]

                    if col not in column_info:
                        column_info[col] = {
                            "dtype": str(series.dtype),
                            "non_null_count": 0,
                            "null_count": 0,
                            "whitespace_only_count": 0,
                            "numeric_non_null_count": 0,
                            "text_non_null_count": 0,
                            "sample_values": [],
                            "unique_sample_values": set(),
                        }

                    info = column_info[col]

                    info["non_null_count"] += int(series.notna().sum())
                    info["null_count"] += int(series.isna().sum())

                    text_series = series.astype("string")

                    whitespace_count = int(
                        (
                            text_series.notna()
                            & text_series.str.strip().eq("")
                        ).sum()
                    )

                    info["whitespace_only_count"] += whitespace_count

                    numeric_series = pd.to_numeric(
                        series,
                        errors="coerce"
                    )

                    numeric_count = int(numeric_series.notna().sum())

                    info["numeric_non_null_count"] += numeric_count
                    info["text_non_null_count"] += (
                        int(series.notna().sum()) - numeric_count
                    )

                    # Keep up to five distinct sample values.
                    for value in series.dropna().head(20):

                        safe_value = json_safe(value)
                        sample_key = str(safe_value)

                        if sample_key not in info["unique_sample_values"]:
                            info["unique_sample_values"].add(sample_key)
                            info["sample_values"].append(safe_value)

                        if len(info["sample_values"]) >= 5:
                            break

                # Target distributions
                if "target-class" in chunk.columns:
                    counts = chunk["target-class"].value_counts(
                        dropna=False
                    )

                    for label, count in counts.items():
                        key = str(json_safe(label))
                        target_counts[key] = (
                            target_counts.get(key, 0) + int(count)
                        )

                if "target-class-name" in chunk.columns:
                    counts = chunk["target-class-name"].value_counts(
                        dropna=False
                    )

                    for label, count in counts.items():
                        key = str(json_safe(label))
                        target_name_counts[key] = (
                            target_name_counts.get(key, 0) + int(count)
                        )

                # Timestamp validation
                if "@timestamp" in chunk.columns:

                    timestamps = chunk["@timestamp"]

                    parsed = pd.to_datetime(
                        timestamps,
                        errors="coerce",
                        utc=True
                    )

                    timestamp_total += int(timestamps.notna().sum())
                    timestamp_invalid += int(
                        (
                            timestamps.notna()
                            & parsed.isna()
                        ).sum()
                    )

                print(
                    f"Processed chunk {chunk_number} "
                    f"| Total rows: {total_rows:,}"
                )

    # Convert sets to JSON-safe output.
    for col in column_info:
        column_info[col]["unique_sample_values"] = len(
            column_info[col]["unique_sample_values"]
        )

    result = {
        "file": csv_name,
        "source_archive": archive_name,
        "total_rows": total_rows,
        "total_columns": len(columns) if columns else 0,
        "columns": columns,
        "column_profiles": column_info,
        "target_class_distribution": target_counts,
        "target_class_name_distribution": target_name_counts,
        "timestamp_validation": {
            "non_null_timestamps": timestamp_total,
            "invalid_timestamps": timestamp_invalid,
        },
    }

    print(f"\nRows: {total_rows:,}")
    print(f"Columns: {len(columns) if columns else 0}")
    print(f"Target distribution: {target_counts}")

    if timestamp_total > 0:
        print(
            "Invalid timestamps: "
            f"{timestamp_invalid:,} / {timestamp_total:,}"
        )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    all_results = []

    for file_info in FILES_TO_PROFILE:

        result = profile_file(
            file_info["archive"],
            file_info["csv"]
        )

        all_results.append(result)

    report_path = REPORT_DIR / "raw_data_profile.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("PROFILE COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"Report saved to:\n{report_path}")


if __name__ == "__main__":
    main()

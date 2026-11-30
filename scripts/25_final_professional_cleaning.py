
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "cleaned"

OUTPUT_DIR = ROOT / "data" / "final_cleaned"
MODEL_DIR = ROOT / "data" / "final_model_candidates"

REPORT_DIR = ROOT / "reports" / "final_cleaning"

for folder in [OUTPUT_DIR, MODEL_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASETS
# ============================================================

DATASETS = [
    ("drift-engineered_cleaned.csv", "drift-engineered"),
    ("drift-fasttext_cleaned.csv", "drift-fasttext"),
    ("drift-all_cleaned.csv", "drift-all"),
    ("imbalanced-5_engineered_cleaned.csv", "imbalanced-5-engineered"),
    ("imbalanced-5-fasttext_cleaned.csv", "imbalanced-5-fasttext"),
    ("imbalanced-10_engineered_cleaned.csv", "imbalanced-10-engineered"),
    ("imbalanced-10-fasttext_cleaned.csv", "imbalanced-10-fasttext"),
]

CHUNK_SIZE = 50_000


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_text(series):
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
    )


def normalize_family(series):

    normalized = normalize_text(series)

    # Preserve the original normalized label separately.
    # Remove the hash/sample suffix only in the derived family field.

    return normalized.str.split("-", n=1).str[0]


# ============================================================
# CLEAN ONE DATASET
# ============================================================

def clean_dataset(filename, dataset_name):

    source = INPUT_DIR / filename

    if not source.exists():
        raise FileNotFoundError(
            f"Missing validated input: {source}"
        )

    print("\n" + "=" * 70)
    print("FINAL PROFESSIONAL CLEANING:", dataset_name)
    print("=" * 70)

    final_path = OUTPUT_DIR / f"{dataset_name}_final.csv"
    model_path = MODEL_DIR / f"{dataset_name}_candidate.csv"

    if final_path.exists():
        final_path.unlink()

    if model_path.exists():
        model_path.unlink()

    total_rows = 0
    total_invalid_numeric = 0
    total_missing = 0
    total_duplicates = 0
    binary_counts = {}
    family_counts = {}

    original_columns = None
    feature_columns = None

    reader = pd.read_csv(
        source,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_number, chunk in enumerate(reader, 1):

        # ----------------------------------------------------
        # SCHEMA
        # ----------------------------------------------------

        chunk.columns = chunk.columns.str.strip()

        if original_columns is None:
            original_columns = list(chunk.columns)

            if "target-class" not in original_columns:
                raise ValueError("Missing target-class")

            if "target" not in original_columns and \
               "target-class-name" not in original_columns:
                raise ValueError("Missing family label column")

            if "target" in original_columns:
                family_column = "target"
            else:
                family_column = "target-class-name"

            feature_columns = [
                col for col in original_columns
                if col not in {
                    "target-class",
                    "target",
                    "target-class-name",
                    "@timestamp",
                }
            ]

        elif list(chunk.columns) != original_columns:
            raise ValueError("Column schema changed between chunks")

        # ----------------------------------------------------
        # MISSING VALUE CHECK
        # ----------------------------------------------------

        missing_count = int(chunk.isna().sum().sum())
        total_missing += missing_count

        if missing_count:
            raise ValueError(
                f"Missing values detected in {dataset_name}. "
                "No automatic imputation was applied."
            )

        # ----------------------------------------------------
        # BINARY LABEL
        # ----------------------------------------------------

        binary = pd.to_numeric(
            chunk["target-class"],
            errors="coerce"
        )

        if binary.isna().any():
            raise ValueError("Invalid binary labels detected")

        if not binary.isin([0, 1]).all():
            raise ValueError(
                "Binary label contains values other than 0 and 1"
            )

        chunk["target-class"] = binary.astype("int8")

        # ----------------------------------------------------
        # FAMILY LABEL
        # ----------------------------------------------------

        family_original = normalize_text(
            chunk[family_column]
        )

        if family_original.isna().any() or \
           family_original.eq("").any():
            raise ValueError("Empty family labels detected")

        chunk[family_column] = family_original

        chunk["target-family"] = normalize_family(
            family_original
        )

        # ----------------------------------------------------
        # LABEL CONSISTENCY
        # ----------------------------------------------------

        is_goodware = chunk["target-class"].eq(0)
        family_goodware = chunk["target-family"].eq("goodware")

        if not (is_goodware == family_goodware).all():
            raise ValueError(
                "Binary and family labels are inconsistent"
            )

        # ----------------------------------------------------
        # NUMERIC VALIDATION
        # ----------------------------------------------------

        numeric_columns = chunk.select_dtypes(
            include=[np.number]
        ).columns

        for column in numeric_columns:

            values = chunk[column].to_numpy(
                dtype="float64",
                copy=False
            )

            invalid = ~np.isfinite(values)

            total_invalid_numeric += int(invalid.sum())

            if invalid.any():
                raise ValueError(
                    f"Non-finite values detected in {column}"
                )

        # ----------------------------------------------------
        # DUPLICATE MONITORING
        # ----------------------------------------------------

        duplicates = int(
            chunk.duplicated(keep="first").sum()
        )

        total_duplicates += duplicates

        # IMPORTANT:
        # No rows are deleted.
        # Repeated observations are preserved.
        # Cross-chunk duplicate counts are not included here.

        # ----------------------------------------------------
        # DISTRIBUTIONS
        # ----------------------------------------------------

        for key, value in (
            chunk["target-class"].value_counts().items()
        ):
            binary_counts[str(int(key))] = (
                binary_counts.get(str(int(key)), 0)
                + int(value)
            )

        for key, value in (
            chunk["target-family"].value_counts().items()
        ):
            family_counts[str(key)] = (
                family_counts.get(str(key), 0)
                + int(value)
            )

        # ----------------------------------------------------
        # FULL FINAL DATASET
        # ----------------------------------------------------

        chunk.to_csv(
            final_path,
            mode="a",
            index=False,
            header=(total_rows == 0),
            encoding="utf-8-sig"
        )

        # ----------------------------------------------------
        # MODEL CANDIDATE
        # ----------------------------------------------------

        model_chunk = chunk.drop(
            columns=["@timestamp"],
            errors="ignore"
        )

        model_chunk.to_csv(
            model_path,
            mode="a",
            index=False,
            header=(total_rows == 0),
            encoding="utf-8-sig"
        )

        total_rows += len(chunk)

        print(
            f"Chunk {chunk_number}: "
            f"{total_rows:,} rows validated"
        )

    result = {
        "dataset": dataset_name,
        "input_file": filename,
        "total_rows": total_rows,
        "original_columns": len(original_columns),
        "final_columns": len(original_columns) + 1,
        "model_candidate_columns": (
            len(original_columns)
            + 1
            - int("@timestamp" in original_columns)
        ),
        "missing_values": total_missing,
        "non_finite_numeric_values": total_invalid_numeric,
        "within_chunk_exact_duplicates_observed": total_duplicates,
        "rows_deleted": 0,
        "binary_distribution": binary_counts,
        "family_distribution": family_counts,
        "family_column": family_column,
        "timestamp_preserved_in_final": (
            "@timestamp" in original_columns
        ),
        "timestamp_excluded_from_candidate": True,
        "conflicting_labels_corrected": False,
        "duplicate_rows_removed": False,
        "data_modified": True,
        "final_file": str(final_path),
        "candidate_file": str(model_path),
    }

    print("\nFINAL RESULT")
    print("-" * 55)

    for key, value in result.items():
        print(f"{key}: {value}")

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    results = []
    failures = []

    print("=" * 70)
    print("RADAR FINAL PROFESSIONAL DATA CLEANING")
    print("=" * 70)

    for filename, dataset_name in DATASETS:

        try:
            result = clean_dataset(filename, dataset_name)
            results.append(result)

        except Exception as error:

            failures.append({
                "dataset": dataset_name,
                "error": str(error)
            })

            print("\nFAILED:", dataset_name)
            print(error)

    report = {
        "project": "RADAR Dataset",
        "stage": "Final Professional Cleaning",
        "successful_datasets": len(results),
        "failed_datasets": len(failures),
        "policy": {
            "binary_labels": "Validated and converted to int8",
            "family_labels": "Normalized and preserved",
            "derived_family": "Separate target-family column",
            "timestamps": "Preserved in final data, excluded from candidates",
            "missing_values": "No silent imputation",
            "non_finite_values": "Rejected",
            "duplicates": "Preserved",
            "conflicting_labels": "Preserved without automatic correction",
            "original_data": "Never modified",
        },
        "results": results,
        "failures": failures,
    }

    report_path = REPORT_DIR / "final_cleaning_report.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    if results:
        pd.DataFrame(results).to_csv(
            REPORT_DIR / "final_cleaning_summary.csv",
            index=False,
            encoding="utf-8-sig"
        )

    print("\n" + "=" * 70)
    print("FINAL CLEANING FINISHED")
    print("=" * 70)

    print("Successful:", len(results))
    print("Failed:", len(failures))
    print("Report:", report_path)

    print("\nOriginal ZIP files and source datasets were not modified.")


if __name__ == "__main__":
    main()

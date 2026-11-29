
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_DIR = (
    PROJECT_ROOT
    / "data"
    / "extracted"
    / "JamilIsp-RADAR-cb0c4c2"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "cleaned"
REPORT_DIR = PROJECT_ROOT / "reports" / "data_cleaning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Dataset schema
# ============================================================

FEATURE_COLUMNS = [
    "File_Delete_archived",
    "File_created",
    "File_creation_time_changed",
    "Pipe_Created",
    "Process_Create",
    "Registry_value_set",
    "process-related",
    "file-related",
    "network-related",
    "driver-related",
    "registry-related",
    "suspicious_path",
    "system_executable",
    "path_length",
    "directory_depth",
    "process_vs_parent_freq_ratio",
    "process_name_length",
    "executable_depth_diff",
    "parent_is_system_executable",
    "extension_similarity",
    "file_name_entropy",
]

BINARY_COLUMNS = [
    "File_Delete_archived",
    "File_created",
    "File_creation_time_changed",
    "Pipe_Created",
    "Process_Create",
    "Registry_value_set",
    "process-related",
    "file-related",
    "network-related",
    "driver-related",
    "registry-related",
    "suspicious_path",
    "system_executable",
    "parent_is_system_executable",
    "extension_similarity",
]

LABEL_COLUMN = "target-class"
METADATA_COLUMN = "target-class-name"

EXPECTED_COLUMNS = FEATURE_COLUMNS + [
    LABEL_COLUMN,
    METADATA_COLUMN,
]


# ============================================================
# Read source CSV directly from nested ZIP
# ============================================================

def load_dataset(tag: str) -> pd.DataFrame:
    zip_path = SOURCE_DIR / f"dataset-imbalanced-{tag}.zip"
    csv_name = f"dataset-imbalanced-{tag}-engineered.csv"

    if not zip_path.exists():
        raise FileNotFoundError(f"Source ZIP not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as archive:
        if csv_name not in archive.namelist():
            raise FileNotFoundError(
                f"CSV member '{csv_name}' not found in {zip_path.name}"
            )

        raw_bytes = archive.read(csv_name)

    try:
        return pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(
            io.BytesIO(raw_bytes),
            encoding="latin-1",
            low_memory=False,
        )


# ============================================================
# Validation
# ============================================================

def validate_dataset(df: pd.DataFrame, tag: str) -> dict:

    errors = []

    if df.columns.duplicated().any():
        errors.append("Duplicate column names detected.")

    missing_columns = [
        col for col in EXPECTED_COLUMNS if col not in df.columns
    ]

    unexpected_columns = [
        col for col in df.columns if col not in EXPECTED_COLUMNS
    ]

    if missing_columns:
        errors.append(f"Missing columns: {missing_columns}")

    if unexpected_columns:
        errors.append(f"Unexpected columns: {unexpected_columns}")

    if errors:
        raise ValueError(
            f"Schema validation failed for imbalanced-{tag}: "
            + " | ".join(errors)
        )

    # Keep the expected column order without changing values.
    df = df[EXPECTED_COLUMNS].copy()

    if df.empty:
        raise ValueError(f"Dataset imbalanced-{tag} is empty.")

    # Numeric feature validation.
    for col in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(
                f"Feature '{col}' is not numeric: {df[col].dtype}"
            )
            continue

        if df[col].isna().any():
            errors.append(
                f"Feature '{col}' contains missing values."
            )
            continue

        values = df[col].to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            errors.append(
                f"Feature '{col}' contains infinite or non-finite values."
            )

    # Binary feature validation.
    for col in BINARY_COLUMNS:
        if col in df.columns:
            invalid_values = sorted(
                set(df[col].dropna().unique()) - {0, 1}
            )

            if invalid_values:
                errors.append(
                    f"Binary feature '{col}' has unexpected values: "
                    f"{invalid_values[:10]}"
                )

    # Label validation.
    if not pd.api.types.is_integer_dtype(df[LABEL_COLUMN]):
        errors.append("target-class must have an integer data type.")

    invalid_labels = sorted(
        set(df[LABEL_COLUMN].dropna().unique()) - {0, 1}
    )

    if invalid_labels:
        errors.append(f"Unexpected target-class values: {invalid_labels}")

    if df[LABEL_COLUMN].isna().any():
        errors.append("target-class contains missing values.")

    if df[METADATA_COLUMN].isna().any():
        errors.append("target-class-name contains missing values.")

    if not df[METADATA_COLUMN].astype(str).str.strip().ne("").all():
        errors.append("target-class-name contains empty strings.")

    # Goodware metadata consistency.
    goodware_names = df.loc[
        df[LABEL_COLUMN] == 0, METADATA_COLUMN
    ].astype(str).str.lower()

    if not goodware_names.eq("goodware").all():
        errors.append(
            "Some target-class=0 rows do not have target-class-name='goodware'."
        )

    ransomware_names = df.loc[
        df[LABEL_COLUMN] == 1, METADATA_COLUMN
    ].astype(str).str.lower()

    if ransomware_names.eq("goodware").any():
        errors.append(
            "Some ransomware rows have target-class-name='goodware'."
        )

    if errors:
        raise ValueError(
            f"Data validation failed for imbalanced-{tag}:\n- "
            + "\n- ".join(errors)
        )

    return df


# ============================================================
# Cleaning audit
# ============================================================

def create_audit(df: pd.DataFrame, tag: str) -> dict:

    feature_groups = df.groupby(
        FEATURE_COLUMNS,
        dropna=False,
        sort=False,
    )

    group_ids = feature_groups.ngroup().to_numpy()
    number_of_groups = int(group_ids.max() + 1)

    group_sizes = np.bincount(
        group_ids,
        minlength=number_of_groups,
    )

    group_label_counts = feature_groups[LABEL_COLUMN].nunique().to_numpy()

    conflicting_group_mask = group_label_counts > 1
    conflicting_rows = int(
        group_sizes[conflicting_group_mask].sum()
    )

    label_counts = (
        df[LABEL_COLUMN]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return {
        "dataset": f"imbalanced-{tag}",
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "feature_count": len(FEATURE_COLUMNS),
        "missing_values": int(df.isna().sum().sum()),
        "non_finite_feature_values": int(
            sum(
                (~np.isfinite(df[col].to_numpy(dtype=np.float64))).sum()
                for col in FEATURE_COLUMNS
            )
        ),
        "duplicate_full_rows": int(df.duplicated().sum()),
        "unique_feature_combinations": number_of_groups,
        "repeated_feature_rows": int(
            (group_sizes[group_ids] > 1).sum()
        ),
        "conflicting_feature_groups": int(
            conflicting_group_mask.sum()
        ),
        "conflicting_feature_rows": conflicting_rows,
        "goodware_rows": int(label_counts.get(0, 0)),
        "ransomware_rows": int(label_counts.get(1, 0)),
        "unique_target_class_names": int(
            df[METADATA_COLUMN].nunique()
        ),
        "dtypes": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },
    }


# ============================================================
# Main
# ============================================================

def main():

    audit_records = []

    for tag in ["5", "10"]:

        print(f"\nProcessing imbalanced-{tag}...")

        source_df = load_dataset(tag)
        original_row_count = len(source_df)

        print(f"Source shape: {source_df.shape}")

        validated_df = validate_dataset(source_df, tag)

        before_audit = create_audit(validated_df, tag)

        # No rows or features are removed.
        # No imputation, clipping, deduplication, or scaling is applied.
        cleaned_df = validated_df.copy()

        if len(cleaned_df) != original_row_count:
            raise RuntimeError(
                f"Unexpected row loss in imbalanced-{tag}."
            )

        if not cleaned_df.equals(validated_df):
            raise RuntimeError(
                f"Data values changed unexpectedly in imbalanced-{tag}."
            )

        output_path = (
            OUTPUT_DIR
            / f"imbalanced-{tag}_engineered_cleaned.csv"
        )

        cleaned_df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
        )

        # Re-read the output and verify it was saved correctly.
        saved_df = pd.read_csv(output_path, low_memory=False)
        saved_df = validate_dataset(saved_df, tag)

        if len(saved_df) != original_row_count:
            raise RuntimeError(
                f"Saved row count mismatch in imbalanced-{tag}."
            )

        if list(saved_df.columns) != EXPECTED_COLUMNS:
            raise RuntimeError(
                f"Saved column order mismatch in imbalanced-{tag}."
            )

        after_audit = create_audit(saved_df, tag)

        if (
            before_audit["rows"] != after_audit["rows"]
            or before_audit["duplicate_full_rows"]
            != after_audit["duplicate_full_rows"]
            or before_audit["conflicting_feature_rows"]
            != after_audit["conflicting_feature_rows"]
        ):
            raise RuntimeError(
                f"Audit mismatch after saving imbalanced-{tag}."
            )

        audit_records.append({
            "dataset": f"imbalanced-{tag}",
            "before": before_audit,
            "after": after_audit,
            "output_file": str(output_path),
            "row_count_preserved": True,
            "columns_preserved": True,
            "values_preserved": True,
            "validation_passed": True,
        })

        print(f"Saved: {output_path}")
        print(f"Rows preserved: {len(saved_df):,}")
        print(
            "Duplicate rows retained:",
            after_audit["duplicate_full_rows"],
        )
        print(
            "Conflicting feature rows retained:",
            after_audit["conflicting_feature_rows"],
        )
        print("Validation: PASSED")

    # JSON audit report.
    json_path = REPORT_DIR / "cleaning_audit.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            audit_records,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Compact CSV summary.
    summary_rows = []

    for record in audit_records:
        before = record["before"]
        after = record["after"]

        summary_rows.append({
            "dataset": record["dataset"],
            "rows_before": before["rows"],
            "rows_after": after["rows"],
            "columns": after["columns"],
            "missing_values_after": after["missing_values"],
            "duplicate_rows_retained": after["duplicate_full_rows"],
            "unique_feature_combinations": after[
                "unique_feature_combinations"
            ],
            "conflicting_feature_groups": after[
                "conflicting_feature_groups"
            ],
            "conflicting_rows_retained": after[
                "conflicting_feature_rows"
            ],
            "goodware_rows": after["goodware_rows"],
            "ransomware_rows": after["ransomware_rows"],
            "validation_passed": record["validation_passed"],
        })

    summary_path = REPORT_DIR / "cleaning_summary.csv"

    pd.DataFrame(summary_rows).to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Document cleaning decisions.
    decisions_path = REPORT_DIR / "cleaning_decisions.md"

    decisions = """# Data Cleaning Decisions

## Scope
The cleaning stage processes the engineered CSV datasets from RADAR:
- Imbalanced-5
- Imbalanced-10

## Applied actions
- Read source CSV files directly from their nested ZIP archives.
- Validated the expected 21 engineered features and two target columns.
- Validated numeric feature types and finite values.
- Validated binary feature values.
- Validated target labels and Goodware metadata consistency.
- Preserved the original column order.

## Non-destructive decisions
- No rows were removed.
- Duplicate rows were retained.
- Conflicting feature signatures were retained.
- Rare features were retained.
- No missing-value imputation was applied.
- No outlier clipping or removal was applied.
- No feature scaling or normalization was applied.
- target-class was preserved as the target label.
- target-class-name was preserved as metadata and must not be used as a model feature.
- process_vs_parent_freq_ratio was retained in the canonical cleaned dataset and flagged for separate leakage review.

## Output
Cleaned CSV files are saved under data/cleaned.
Audit reports are saved under reports/data_cleaning.

Original ZIP archives and extracted source files are not modified.
"""

    decisions_path.write_text(decisions, encoding="utf-8")

    print("\n========================================")
    print("DATA CLEANING COMPLETED SUCCESSFULLY")
    print("========================================")
    print(f"Cleaned datasets: {OUTPUT_DIR}")
    print(f"Audit reports: {REPORT_DIR}")
    print(f"JSON: {json_path.name}")
    print(f"CSV: {summary_path.name}")
    print(f"Decisions: {decisions_path.name}")


if __name__ == "__main__":
    main()

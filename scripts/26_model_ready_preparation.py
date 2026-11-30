
from pathlib import Path
import json
import time
import traceback

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "data" / "final_cleaned"

BINARY_OUTPUT_DIR = ROOT / "data" / "model_ready" / "binary"
FAMILY_OUTPUT_DIR = ROOT / "data" / "model_ready" / "family"

BINARY_QUARANTINE_DIR = (
    ROOT / "data" / "quarantine" / "binary_conflicts"
)

FAMILY_QUARANTINE_DIR = (
    ROOT / "data" / "quarantine" / "family_conflicts"
)

REPORT_DIR = ROOT / "reports" / "model_ready"

for directory in [
    BINARY_OUTPUT_DIR,
    FAMILY_OUTPUT_DIR,
    BINARY_QUARANTINE_DIR,
    FAMILY_QUARANTINE_DIR,
    REPORT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. DATASET CONFIGURATION
# ============================================================

DATASETS = [
    "drift-engineered",
    "drift-fasttext",
    "drift-all",
    "imbalanced-5-engineered",
    "imbalanced-5-fasttext",
    "imbalanced-10-engineered",
    "imbalanced-10-fasttext",
]

BINARY_LABEL_COLUMN = "target-class"
FAMILY_LABEL_COLUMN = "target-family"

# These columns are labels or metadata, never model features.
EXCLUDED_COLUMNS = {
    "target-class",
    "target",
    "target-class-name",
    "target-family",
    "@timestamp",
    "timestamp",
}

REPORT_PATH = (
    REPORT_DIR / "model_ready_preparation_report.json"
)


# ============================================================
# 3. GENERAL VALIDATION
# ============================================================

def validate_input_schema(df, dataset_name):
    """Validate the input before preparing either task."""

    if df.empty:
        raise ValueError(
            f"{dataset_name}: input dataset is empty."
        )

    if not df.columns.is_unique:
        raise ValueError(
            f"{dataset_name}: duplicate column names detected."
        )

    required_columns = [
        BINARY_LABEL_COLUMN,
        FAMILY_LABEL_COLUMN,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: missing required columns: "
            f"{missing_columns}"
        )

    # Validate binary labels without silently changing them.
    binary_numeric = pd.to_numeric(
        df[BINARY_LABEL_COLUMN],
        errors="raise",
    )

    if binary_numeric.isna().any():
        raise ValueError(
            f"{dataset_name}: missing binary labels detected."
        )

    if not binary_numeric.isin([0, 1]).all():
        invalid_values = (
            binary_numeric[
                ~binary_numeric.isin([0, 1])
            ]
            .value_counts()
            .head(10)
            .to_dict()
        )

        raise ValueError(
            f"{dataset_name}: invalid binary labels: "
            f"{invalid_values}"
        )

    # Store the validated binary label as int8.
    df[BINARY_LABEL_COLUMN] = binary_numeric.astype(
        np.int8
    )

    # Validate family labels.
    family_labels = (
        df[FAMILY_LABEL_COLUMN]
        .astype("string")
        .str.strip()
    )

    if family_labels.isna().any():
        raise ValueError(
            f"{dataset_name}: missing family labels detected."
        )

    if family_labels.eq("").any():
        raise ValueError(
            f"{dataset_name}: empty family labels detected."
        )

    df[FAMILY_LABEL_COLUMN] = family_labels.astype(str)

    # --------------------------------------------------------
    # Goodware consistency check
    # --------------------------------------------------------
    # Binary 0 must correspond to family "goodware".
    # Binary 1 must not correspond to family "goodware".
    #
    # NumPy comparison is intentional here.
    # Series.equals() can return False because of metadata
    # differences even when all element values agree.
    # --------------------------------------------------------

    expected_goodware = (
        df[BINARY_LABEL_COLUMN].to_numpy() == 0
    )

    actual_goodware = (
        df[FAMILY_LABEL_COLUMN]
        .str.strip()
        .str.lower()
        .to_numpy() == "goodware"
    )

    inconsistency_mask = (
        expected_goodware != actual_goodware
    )

    bad_count = int(
        np.count_nonzero(inconsistency_mask)
    )

    if bad_count > 0:
        examples = df.loc[
            inconsistency_mask,
            [
                BINARY_LABEL_COLUMN,
                FAMILY_LABEL_COLUMN,
            ],
        ].head(10)

        raise ValueError(
            f"{dataset_name}: {bad_count} binary/family "
            f"inconsistencies detected.\n"
            f"Examples:\n{examples.to_string(index=False)}"
        )

    return df


# ============================================================
# 4. FEATURE COLUMN IDENTIFICATION
# ============================================================

def get_feature_columns(df):
    """
    Select columns for grouping and model-ready output.

    Labels and timestamp metadata are excluded.
    Other columns are preserved unless explicitly excluded.
    """

    feature_columns = [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    if not feature_columns:
        raise ValueError(
            "No feature columns remain after excluding labels "
            "and timestamp metadata."
        )

    return feature_columns


# ============================================================
# 5. FEATURE GROUP IDENTIFICATION
# ============================================================

def build_exact_feature_groups(features):
    """
    Assign a group ID to every row with an identical
    complete feature vector.

    This uses exact values, not approximate similarity.
    No feature values are rounded or modified.

    Missing feature values are rejected before grouping.
    """

    if features.isna().any().any():
        missing_counts = (
            features.isna()
            .sum()
            .loc[lambda x: x > 0]
            .to_dict()
        )

        raise ValueError(
            "Missing feature values detected before grouping: "
            f"{missing_counts}"
        )

    # Exact row-wise feature signatures.
    feature_index = pd.MultiIndex.from_frame(features)

    group_codes, unique_groups = pd.factorize(
        feature_index,
        sort=False,
    )

    if (group_codes < 0).any():
        raise ValueError(
            "Feature grouping generated invalid group IDs."
        )

    return group_codes, len(unique_groups)


# ============================================================
# 6. TASK-SPECIFIC CONFLICT ANALYSIS
# ============================================================

def analyze_label_conflicts(
    group_codes,
    labels,
):
    """
    Find feature groups associated with more than one
    target label.

    Every row belonging to a conflicting group is quarantined
    for that task. No label is guessed or corrected.
    """

    grouping = pd.DataFrame({
        "group_id": group_codes,
        "label": np.asarray(labels),
    })

    labels_per_group = (
        grouping
        .groupby("group_id", sort=False)["label"]
        .nunique(dropna=False)
    )

    conflicting_group_ids = (
        labels_per_group[
            labels_per_group > 1
        ]
        .index
        .to_numpy()
    )

    conflict_mask = np.isin(
        group_codes,
        conflicting_group_ids,
    )

    return {
        "conflict_mask": conflict_mask,
        "conflicting_groups": int(
            len(conflicting_group_ids)
        ),
        "conflicting_rows": int(
            np.count_nonzero(conflict_mask)
        ),
        "total_groups": int(
            len(labels_per_group)
        ),
    }


# ============================================================
# 7. QUARANTINE EXPORT
# ============================================================

def export_quarantine(
    df,
    conflict_mask,
    output_path,
    task_name,
):
    """
    Export all rows belonging to conflicting feature groups.

    Original labels and original columns are retained for review.
    Source CSV row numbers are included for traceability.
    """

    quarantine = df.loc[conflict_mask].copy()

    # CSV line number:
    # row 1 is the header, so first data row is line 2.
    quarantine.insert(
        0,
        "_source_csv_row",
        quarantine.index.to_numpy() + 2,
    )

    quarantine["_quarantine_reason"] = (
        "Identical complete feature vector has conflicting "
        f"{task_name} labels"
    )

    quarantine["_task"] = task_name

    quarantine.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return len(quarantine)


# ============================================================
# 8. MODEL-READY EXPORT
# ============================================================

def export_model_ready(
    df,
    feature_columns,
    label_column,
    conflict_mask,
    output_path,
    task_name,
):
    """
    Export rows that have no unresolved label conflict
    for the requested task.

    Output structure:
        feature_1
        feature_2
        ...
        target

    The original source dataset is never modified.
    """

    keep_mask = ~conflict_mask

    output = df.loc[
        keep_mask,
        feature_columns,
    ].copy()

    output["target"] = (
        df.loc[keep_mask, label_column]
        .to_numpy()
    )

    if output.empty:
        raise ValueError(
            f"{task_name}: no rows remain after conflict isolation."
        )

    if output["target"].isna().any():
        raise ValueError(
            f"{task_name}: missing target values in output."
        )

    if output[feature_columns].isna().any().any():
        raise ValueError(
            f"{task_name}: missing feature values in output."
        )

    output.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output


# ============================================================
# 9. CLASS DISTRIBUTION
# ============================================================

def get_class_distribution(series):
    """Return JSON-compatible class counts."""

    counts = series.value_counts(
        dropna=False
    )

    return {
        str(label): int(count)
        for label, count in counts.items()
    }


# ============================================================
# 10. PREPARE ONE TASK
# ============================================================

def prepare_task(
    df,
    dataset_name,
    feature_columns,
    group_codes,
    label_column,
    task_name,
    output_dir,
    quarantine_dir,
):
    """
    Prepare one independent classification task.

    Binary and family conflicts are analyzed separately.
    A row may be quarantined for one task and retained
    for the other task.
    """

    print()
    print("-" * 68)
    print(f"TASK: {task_name.upper()}")
    print("-" * 68)

    labels = df[label_column].to_numpy()

    conflict_info = analyze_label_conflicts(
        group_codes,
        labels,
    )

    conflict_mask = conflict_info["conflict_mask"]

    output_path = (
        output_dir / f"{dataset_name}_{task_name}.csv"
    )

    quarantine_path = (
        quarantine_dir
        / f"{dataset_name}_{task_name}_conflicts.csv"
    )

    # Export rows with unresolved conflicts.
    quarantined_rows = export_quarantine(
        df=df,
        conflict_mask=conflict_mask,
        output_path=quarantine_path,
        task_name=task_name,
    )

    # Export rows safe for this task.
    output = export_model_ready(
        df=df,
        feature_columns=feature_columns,
        label_column=label_column,
        conflict_mask=conflict_mask,
        output_path=output_path,
        task_name=task_name,
    )

    original_rows = len(df)
    retained_rows = len(output)

    # --------------------------------------------------------
    # Row accounting validation
    # --------------------------------------------------------

    if retained_rows + quarantined_rows != original_rows:
        raise ValueError(
            f"{dataset_name} / {task_name}: row accounting "
            f"failed. Original={original_rows}, "
            f"retained={retained_rows}, "
            f"quarantined={quarantined_rows}."
        )

    # --------------------------------------------------------
    # Output validation
    # --------------------------------------------------------

    expected_columns = feature_columns + ["target"]

    if list(output.columns) != expected_columns:
        raise ValueError(
            f"{dataset_name} / {task_name}: output schema "
            "does not match expected feature and target columns."
        )

    if output["target"].isna().any():
        raise ValueError(
            f"{dataset_name} / {task_name}: output has "
            "missing labels."
        )

    if output[feature_columns].isna().any().any():
        raise ValueError(
            f"{dataset_name} / {task_name}: output has "
            "missing features."
        )

    if task_name == "binary":
        if not output["target"].isin([0, 1]).all():
            raise ValueError(
                f"{dataset_name}: invalid binary output labels."
            )

    distribution = get_class_distribution(
        output["target"]
    )

    print(f"Original rows:       {original_rows:,}")
    print(f"Retained rows:       {retained_rows:,}")
    print(f"Quarantined rows:    {quarantined_rows:,}")
    print(
        "Conflicting groups:  "
        f"{conflict_info['conflicting_groups']:,}"
    )
    print(
        "Unique feature groups: "
        f"{conflict_info['total_groups']:,}"
    )
    print(f"Output classes:      {distribution}")
    print(f"Saved output:        {output_path}")
    print(f"Saved quarantine:    {quarantine_path}")

    return {
        "task": task_name,
        "label_column": label_column,
        "original_rows": int(original_rows),
        "retained_rows": int(retained_rows),
        "quarantined_rows": int(quarantined_rows),
        "conflicting_groups": int(
            conflict_info["conflicting_groups"]
        ),
        "total_feature_groups": int(
            conflict_info["total_groups"]
        ),
        "feature_count": int(len(feature_columns)),
        "class_distribution": distribution,
        "output_file": str(output_path),
        "quarantine_file": str(quarantine_path),
        "row_accounting_valid": True,
    }


# ============================================================
# 11. PROCESS ONE DATASET
# ============================================================

def process_dataset(dataset_name):
    print()
    print("=" * 72)
    print(f"DATASET: {dataset_name}")
    print("=" * 72)

    input_path = (
        INPUT_DIR / f"{dataset_name}_final.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    print(f"Reading: {input_path}")

    df = pd.read_csv(
        input_path,
        low_memory=False,
    )

    original_rows = len(df)
    original_columns = len(df.columns)

    print(f"Rows:    {original_rows:,}")
    print(f"Columns: {original_columns:,}")

    # --------------------------------------------------------
    # Input validation
    # --------------------------------------------------------

    df = validate_input_schema(
        df,
        dataset_name,
    )

    # --------------------------------------------------------
    # Identify model features
    # --------------------------------------------------------

    feature_columns = get_feature_columns(df)

    print(
        f"Feature columns used for exact grouping: "
        f"{len(feature_columns):,}"
    )

    excluded_present = [
        column
        for column in df.columns
        if column in EXCLUDED_COLUMNS
    ]

    print(
        f"Excluded label/metadata columns: "
        f"{excluded_present}"
    )

    features = df[feature_columns]

    # --------------------------------------------------------
    # Build exact feature groups ONCE.
    #
    # Both classification tasks use the same feature groups,
    # but their label conflicts are evaluated independently.
    # --------------------------------------------------------

    print("Building exact feature groups...")

    group_codes, unique_group_count = (
        build_exact_feature_groups(features)
    )

    print(
        f"Unique exact feature groups: "
        f"{unique_group_count:,}"
    )

    # --------------------------------------------------------
    # Binary ransomware detection
    # --------------------------------------------------------

    binary_result = prepare_task(
        df=df,
        dataset_name=dataset_name,
        feature_columns=feature_columns,
        group_codes=group_codes,
        label_column=BINARY_LABEL_COLUMN,
        task_name="binary",
        output_dir=BINARY_OUTPUT_DIR,
        quarantine_dir=BINARY_QUARANTINE_DIR,
    )

    # --------------------------------------------------------
    # Multiclass family classification
    # Includes Goodware as a class.
    # --------------------------------------------------------

    family_result = prepare_task(
        df=df,
        dataset_name=dataset_name,
        feature_columns=feature_columns,
        group_codes=group_codes,
        label_column=FAMILY_LABEL_COLUMN,
        task_name="family",
        output_dir=FAMILY_OUTPUT_DIR,
        quarantine_dir=FAMILY_QUARANTINE_DIR,
    )

    return {
        "dataset": dataset_name,
        "status": "SUCCESS",
        "input_file": str(input_path),
        "original_rows": int(original_rows),
        "original_columns": int(original_columns),
        "feature_count": int(len(feature_columns)),
        "unique_feature_groups": int(unique_group_count),
        "binary": binary_result,
        "family": family_result,
    }


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    start_time = time.time()

    print()
    print("=" * 72)
    print("STRICT MODEL-READY DATASET PREPARATION")
    print("=" * 72)

    print("Tasks:")
    print("1. Binary ransomware detection")
    print("2. Multiclass ransomware family classification")

    print()
    print("Cleaning policy:")
    print("- Preserve every original source file.")
    print("- Do not guess or overwrite conflicting labels.")
    print("- Isolate conflicting feature groups per task.")
    print("- Do not blindly remove repeated observations.")
    print("- Exclude labels and timestamp metadata from features.")
    print("- Preserve all non-conflicting observations.")
    print("- Do not perform feature selection or data splitting.")

    report = {
        "script": "26_model_ready_preparation.py",
        "method": "Strict task-specific conflict isolation",
        "started_at": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "input_directory": str(INPUT_DIR),
        "binary_output_directory": str(
            BINARY_OUTPUT_DIR
        ),
        "family_output_directory": str(
            FAMILY_OUTPUT_DIR
        ),
        "binary_quarantine_directory": str(
            BINARY_QUARANTINE_DIR
        ),
        "family_quarantine_directory": str(
            FAMILY_QUARANTINE_DIR
        ),
        "datasets": {},
        "successful": 0,
        "failed": 0,
    }

    for dataset_name in DATASETS:

        try:
            result = process_dataset(dataset_name)

            report["datasets"][dataset_name] = result
            report["successful"] += 1

        except Exception as error:

            print()
            print(f"FAILED: {dataset_name}")
            print(f"{type(error).__name__}: {error}")

            traceback.print_exc()

            report["datasets"][dataset_name] = {
                "dataset": dataset_name,
                "status": "FAILED",
                "error_type": type(error).__name__,
                "error": str(error),
            }

            report["failed"] += 1

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    elapsed_seconds = time.time() - start_time

    report["finished_at"] = time.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    report["execution_seconds"] = round(
        elapsed_seconds,
        3,
    )

    report["summary"] = {
        "total_datasets": len(DATASETS),
        "successful": report["successful"],
        "failed": report["failed"],
        "all_successful": (
            report["successful"] == len(DATASETS)
            and report["failed"] == 0
        ),
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print()
    print("=" * 72)
    print("FINAL EXECUTION SUMMARY")
    print("=" * 72)

    print(f"Total datasets: {len(DATASETS)}")
    print(f"Successful:     {report['successful']}")
    print(f"Failed:         {report['failed']}")
    print(f"Time:           {elapsed_seconds:.2f} seconds")
    print(f"Report:         {REPORT_PATH}")

    if report["failed"] == 0:
        print()
        print("ALL DATASETS PROCESSED SUCCESSFULLY.")
    else:
        print()
        print(
            "SOME DATASETS FAILED. "
            "Review the errors before using the outputs."
        )

    print("=" * 72)


if __name__ == "__main__":
    main()

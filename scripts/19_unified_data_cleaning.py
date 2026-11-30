
import os
import json
import zipfile
from pathlib import Path
from itertools import zip_longest

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

SOURCE_DIR = (
    ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
)

OUTPUT_DIR = ROOT / "data" / "cleaned"
REPORT_DIR = ROOT / "reports" / "data_cleaning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000


# ============================================================
# SCHEMAS
# ============================================================

ENGINEERED_FEATURES = [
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

BINARY_FEATURES = [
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

FASTTEXT_COLUMNS = [
    "@timestamp",
    "event.code",
    "event.type",
    "log.level",
    "event.category",
    "event.action",
    "rule.name",
    "user.domain",
    "user.name",
    "process.executable",
    "file.path",
    "process.hash.md5",
    "winlog.event_data.EventType",
    "registry.path",
    "winlog.event_data.Description",
    "winlog.event_data.Signed",
    "winlog.event_data.SignatureStatus",
    "winlog.event_data.Signature",
    "winlog.event_data.Product",
    "file.pe.original_file_name",
    "file.pe.file_version",
    "winlog.event_data.Company",
    "winlog.event_data.Type",
    "winlog.event_data.TerminalSessionId",
    "winlog.event_data.TargetUser",
    "winlog.event_data.TargetProcessId",
    "winlog.event_data.TargetProcessGUID",
    "winlog.event_data.TargetImage",
    "winlog.event_data.SourceUser",
    "process.thread.id",
    "source.port",
    "source.ip",
    "destination.port",
    "destination.ip",
    "winlog.event_data.CallTrace",
    "process.working_directory",
    "file.name",
    "winlog.event_data.ParentUser",
    "process.parent.pid",
    "process.parent.executable",
    "winlog.event_data.LogonId",
    "winlog.event_data.IntegrityLevel",
    "winlog.event_data.GrantedAccess",
    "sysmon.file.is_executable",
    "sysmon.dns.status",
    "dns.question.name",
    "network.transport",
    "network.direction",
]

LABEL = "target-class"
FAMILY_NAME = "target-class-name"
DRIFT_FAMILY = "target"


# ============================================================
# DATASET DEFINITIONS
# ============================================================

DATASETS = [
    {
        "name": "drift-engineered",
        "zip": "dataset-drift.zip",
        "csv": "dataset-drift-engineered.csv",
        "schema": ENGINEERED_FEATURES + [
            LABEL,
            DRIFT_FAMILY,
        ],
        "family_column": DRIFT_FAMILY,
        "binary_features": BINARY_FEATURES,
        "timestamp_column": None,
    },
    {
        "name": "drift-fasttext",
        "zip": "dataset-drift.zip",
        "csv": "dataset-drift-fasttext.csv",
        "schema": FASTTEXT_COLUMNS + [
            FAMILY_NAME,
            LABEL,
        ],
        "family_column": FAMILY_NAME,
        "binary_features": [],
        "timestamp_column": "@timestamp",
    },
    {
        "name": "drift-all",
        "zip": "dataset-drift.zip",
        "csv": "dataset-drift-all.csv",
        "schema": (
            FASTTEXT_COLUMNS
            + ENGINEERED_FEATURES
            + [FAMILY_NAME, LABEL]
        ),
        "family_column": FAMILY_NAME,
        "binary_features": BINARY_FEATURES,
        "timestamp_column": "@timestamp",
    },
    {
        "name": "imbalanced-5-fasttext",
        "zip": "dataset-imbalanced-5.zip",
        "csv": "dataset-imbalanced-5-fasttext.csv",
        "schema": FASTTEXT_COLUMNS + [
            FAMILY_NAME,
            LABEL,
        ],
        "family_column": FAMILY_NAME,
        "binary_features": [],
        "timestamp_column": "@timestamp",
    },
    {
        "name": "imbalanced-10-fasttext",
        "zip": "dataset-imbalanced-10.zip",
        "csv": "dataset-imbalanced-10-fasttext.csv",
        "schema": FASTTEXT_COLUMNS + [
            FAMILY_NAME,
            LABEL,
        ],
        "family_column": FAMILY_NAME,
        "binary_features": [],
        "timestamp_column": "@timestamp",
    },
]


# ============================================================
# SOURCE ACCESS
# ============================================================

def find_csv_member(archive, expected_name):

    matches = [
        member
        for member in archive.namelist()
        if Path(member).name.lower() == expected_name.lower()
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one CSV named {expected_name}; "
            f"found {len(matches)}."
        )

    return matches[0]


# ============================================================
# CHUNK VALIDATION
# ============================================================

def validate_chunk(df, config, chunk_number):

    errors = []

    expected = config["schema"]

    if df.columns.duplicated().any():
        errors.append("Duplicate column names.")

    if list(df.columns) != expected:
        errors.append(
            "Column names or ordering do not match expected schema."
        )

    if df.empty:
        return

    # Missing values in any column.
    missing = df.columns[df.isna().any()].tolist()

    if missing:
        errors.append(
            f"Missing values in columns: {missing[:15]}"
        )

    # Timestamp is retained as metadata, not converted.
    timestamp_col = config["timestamp_column"]

    if timestamp_col:

        timestamp = df[timestamp_col].astype("string")

        if timestamp.isna().any() or (
            timestamp.str.strip() == ""
        ).any():
            errors.append(
                f"Empty or missing timestamp values in {timestamp_col}."
            )

    # Label validation.
    if LABEL not in df.columns:
        errors.append("Missing target-class column.")
    else:

        labels = pd.to_numeric(
            df[LABEL],
            errors="coerce",
        )

        if labels.isna().any():
            errors.append("target-class contains invalid numeric values.")

        elif not labels.isin([0, 1]).all():
            errors.append(
                "target-class contains values outside {0, 1}."
            )

    family_col = config["family_column"]

    if family_col not in df.columns:
        errors.append(
            f"Missing family label column: {family_col}"
        )
    else:

        family = df[family_col].astype("string")

        if family.isna().any() or (
            family.str.strip() == ""
        ).any():
            errors.append(
                f"{family_col} contains empty labels."
            )

        if LABEL in df.columns:

            labels = pd.to_numeric(
                df[LABEL],
                errors="coerce",
            )

            valid = labels.notna()

            goodware = family.str.strip().str.lower().eq("goodware")

            if (
                (labels[valid] == 0)
                & (~goodware[valid])
            ).any():
                errors.append(
                    "Some target-class=0 rows are not labelled Goodware."
                )

            if (
                (labels[valid] == 1)
                & goodware[valid]
            ).any():
                errors.append(
                    "Some target-class=1 rows are labelled Goodware."
                )

    # Numeric validation for all non-label, non-timestamp columns.
    excluded = {
        LABEL,
        family_col,
    }

    if timestamp_col:
        excluded.add(timestamp_col)

    numeric_columns = [
        col for col in df.columns
        if col not in excluded
    ]

    for col in numeric_columns:

        converted = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if converted.isna().any():
            errors.append(
                f"Non-numeric or missing values in numeric column: {col}"
            )
            continue

        values = converted.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            errors.append(
                f"Non-finite values in numeric column: {col}"
            )

    # Validate engineered binary features only.
    for col in config["binary_features"]:

        values = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if values.isna().any():
            errors.append(
                f"Invalid values in binary feature: {col}"
            )
            continue

        if not values.isin([0, 1]).all():
            errors.append(
                f"Binary feature {col} contains values outside {{0, 1}}."
            )

    if errors:

        raise ValueError(
            f"{config['name']} | chunk {chunk_number}:\n- "
            + "\n- ".join(errors)
        )


# ============================================================
# SOURCE TO CLEANED COPY
# ============================================================

def clean_dataset(config):

    name = config["name"]

    zip_path = SOURCE_DIR / config["zip"]

    output_path = OUTPUT_DIR / f"{name}_cleaned.csv"
    temp_path = OUTPUT_DIR / f"{name}_cleaned.tmp.csv"

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    if temp_path.exists():
        temp_path.unlink()

    print("\n" + "=" * 70)
    print(f"CLEANING: {name}")
    print("=" * 70)

    total_rows = 0
    chunk_number = 0
    class_counts = {0: 0, 1: 0}
    family_counts = {}

    try:

        with zipfile.ZipFile(zip_path, "r") as archive:

            member = find_csv_member(
                archive,
                config["csv"],
            )

            print("Source:", member)

            with archive.open(member) as source:

                reader = pd.read_csv(
                    source,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                )

                for chunk in reader:

                    chunk_number += 1

                    validate_chunk(
                        chunk,
                        config,
                        chunk_number,
                    )

                    labels = pd.to_numeric(
                        chunk[LABEL],
                        errors="raise",
                    )

                    counts = labels.value_counts()

                    class_counts[0] += int(counts.get(0, 0))
                    class_counts[1] += int(counts.get(1, 0))

                    families = (
                        chunk[config["family_column"]]
                        .astype(str)
                        .value_counts()
                    )

                    for family, count in families.items():

                        family_counts[family] = (
                            family_counts.get(family, 0)
                            + int(count)
                        )

                    chunk.to_csv(
                        temp_path,
                        mode="w" if chunk_number == 1 else "a",
                        header=(chunk_number == 1),
                        index=False,
                        encoding="utf-8-sig" if chunk_number == 1 else None,
                    )

                    total_rows += len(chunk)

                    print(
                        f"Chunk {chunk_number}: "
                        f"{total_rows:,} rows validated"
                    )

        if total_rows == 0:
            raise ValueError("Dataset is empty.")

        # Independent source/output verification.
        verify_dataset(
            config,
            temp_path,
            total_rows,
        )

        os.replace(temp_path, output_path)

        numeric_columns = [
            col for col in config["schema"]
            if col not in {
                LABEL,
                config["family_column"],
                config["timestamp_column"],
            }
        ]

        result = {
            "dataset": name,
            "source_archive": config["zip"],
            "source_csv": config["csv"],
            "output_file": str(output_path),
            "rows": total_rows,
            "columns": len(config["schema"]),
            "numeric_non_label_columns": len(numeric_columns),
            "timestamp_column": config["timestamp_column"],
            "binary_features_validated": config["binary_features"],
            "goodware_rows": class_counts[0],
            "ransomware_rows": class_counts[1],
            "family_distribution": family_counts,
            "row_count_preserved": True,
            "column_order_preserved": True,
            "value_verification_passed": True,
            "validation_passed": True,
            "transformations": [],
            "duplicates_removed": 0,
            "conflicting_labels_removed": 0,
            "imputation_applied": False,
            "scaling_applied": False,
        }

        print("\nVALIDATION PASSED")
        print("Rows:", f"{total_rows:,}")
        print("Columns:", len(config["schema"]))
        print("Goodware:", f"{class_counts[0]:,}")
        print("Ransomware:", f"{class_counts[1]:,}")
        print("Saved:", output_path)

        return result

    except Exception:

        if temp_path.exists():
            temp_path.unlink()

        raise


# ============================================================
# INDEPENDENT VERIFICATION
# ============================================================

def verify_dataset(config, output_path, expected_rows):

    print("Verifying saved CSV against original...")

    zip_path = SOURCE_DIR / config["zip"]

    source_rows = 0
    output_rows = 0

    with zipfile.ZipFile(zip_path, "r") as archive:

        member = find_csv_member(
            archive,
            config["csv"],
        )

        with archive.open(member) as source, open(
            output_path,
            "rb",
        ) as output:

            source_reader = pd.read_csv(
                source,
                chunksize=CHUNK_SIZE,
                low_memory=False,
                float_precision="round_trip",
            )

            output_reader = pd.read_csv(
                output,
                chunksize=CHUNK_SIZE,
                low_memory=False,
                float_precision="round_trip",
            )

            sentinel = object()

            for source_chunk, output_chunk in zip_longest(
                source_reader,
                output_reader,
                fillvalue=sentinel,
            ):

                if (
                    source_chunk is sentinel
                    or output_chunk is sentinel
                ):
                    raise RuntimeError(
                        "Source and output have different chunk counts."
                    )

                if list(source_chunk.columns) != list(
                    output_chunk.columns
                ):
                    raise RuntimeError(
                        "Source/output column mismatch."
                    )

                if len(source_chunk) != len(output_chunk):
                    raise RuntimeError(
                        "Source/output chunk row count mismatch."
                    )

                try:
                    pd.testing.assert_frame_equal(
                        source_chunk,
                        output_chunk,
                        check_dtype=False,
                        check_exact=True,
                        check_names=True,
                    )

                except AssertionError as error:
                    raise RuntimeError(
                        "Source/output value verification failed: "
                        + str(error)
                    )

                source_rows += len(source_chunk)
                output_rows += len(output_chunk)

    if source_rows != expected_rows:
        raise RuntimeError("Source row count mismatch.")

    if output_rows != expected_rows:
        raise RuntimeError("Output row count mismatch.")

    print("Exact parsed-value verification: PASSED")


# ============================================================
# MAIN
# ============================================================

def main():

    results = []
    errors = []

    for config in DATASETS:

        try:

            result = clean_dataset(config)
            results.append(result)

        except Exception as error:

            print("\nFAILED:", config["name"])
            print(error)

            errors.append({
                "dataset": config["name"],
                "error": str(error),
            })

    # Reports.
    json_path = REPORT_DIR / "unified_cleaning_audit.json"

    report = {
        "purpose": (
            "Non-destructive structural and value validation "
            "of the five remaining RADAR dataset representations."
        ),
        "original_data_modified": False,
        "duplicates_removed": False,
        "conflicting_labels_removed": False,
        "imputation_applied": False,
        "scaling_applied": False,
        "successful_datasets": results,
        "failed_datasets": errors,
    }

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    summary_rows = []

    for result in results:

        summary_rows.append({
            "dataset": result["dataset"],
            "rows": result["rows"],
            "columns": result["columns"],
            "numeric_non_label_columns":
                result["numeric_non_label_columns"],
            "goodware_rows": result["goodware_rows"],
            "ransomware_rows": result["ransomware_rows"],
            "validation_passed": result["validation_passed"],
            "value_verification_passed":
                result["value_verification_passed"],
        })

    summary_path = REPORT_DIR / "unified_cleaning_summary.csv"

    pd.DataFrame(summary_rows).to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 70)
    print("UNIFIED CLEANING FINISHED")
    print("=" * 70)

    print("Successful:", len(results))
    print("Failed:", len(errors))
    print("JSON:", json_path)
    print("Summary:", summary_path)

    if errors:
        raise RuntimeError(
            "Some datasets failed. Review the errors before proceeding."
        )

    print("\nALL FIVE DATASETS PASSED.")


if __name__ == "__main__":
    main()

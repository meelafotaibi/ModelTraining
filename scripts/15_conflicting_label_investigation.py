from pathlib import Path
import zipfile
import sqlite3
import tempfile
import os
import json

import pandas as pd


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

REPORT_DIR = ROOT / "reports" / "conflicting_label_investigation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

DATASETS = [
    {
        "name": "drift-engineered",
        "archive": "dataset-drift.zip",
        "csv": "dataset-drift-engineered.csv",
    },
    {
        "name": "drift-fasttext",
        "archive": "dataset-drift.zip",
        "csv": "dataset-drift-fasttext.csv",
    },
    {
        "name": "drift-all",
        "archive": "dataset-drift.zip",
        "csv": "dataset-drift-all.csv",
    },
    {
        "name": "imbalanced-5-engineered",
        "archive": "dataset-imbalanced-5.zip",
        "csv": "dataset-imbalanced-5-engineered.csv",
    },
    {
        "name": "imbalanced-5-fasttext",
        "archive": "dataset-imbalanced-5.zip",
        "csv": "dataset-imbalanced-5-fasttext.csv",
    },
    {
        "name": "imbalanced-10-engineered",
        "archive": "dataset-imbalanced-10.zip",
        "csv": "dataset-imbalanced-10-engineered.csv",
    },
    {
        "name": "imbalanced-10-fasttext",
        "archive": "dataset-imbalanced-10.zip",
        "csv": "dataset-imbalanced-10-fasttext.csv",
    },
]


# ============================================================
# SETTINGS
# ============================================================

CHUNK_SIZE = 50_000
MAX_EXAMPLES_PER_DATASET = 100

# These columns describe the target, not input features.
POSSIBLE_LABEL_COLUMNS = {
    "target-class",
    "target-class-name",
    "target",
}


# ============================================================
# HELPERS
# ============================================================

def find_csv_member(archive, expected_csv):
    """
    Find the expected CSV directly inside the ZIP archive.
    No nested ZIP assumption is made.
    """

    members = archive.namelist()

    for member in members:
        if Path(member).name.lower() == expected_csv.lower():
            return member

    available_csvs = [
        member for member in members
        if member.lower().endswith(".csv")
    ]

    raise FileNotFoundError(
        f"Could not find {expected_csv} inside the archive.\n"
        f"Available CSV files: {available_csvs}"
    )


def normalize_label(value):
    """
    Normalize label values for comparison.
    """

    if value is None:
        return ""

    return str(value).strip()


def determine_label_columns(columns):
    """
    Identify binary and family label columns.

    target-class is preferred as the binary label.
    target-class-name is preferred as the family label.
    The drift engineered dataset uses target as its
    second label column.
    """

    if "target-class" in columns:
        binary_column = "target-class"
    elif "target" in columns:
        binary_column = "target"
    else:
        raise ValueError(
            "Could not identify a binary target column."
        )

    if "target-class-name" in columns:
        family_column = "target-class-name"
    elif "target" in columns and binary_column != "target":
        family_column = "target"
    else:
        family_column = None

    return binary_column, family_column


def create_database(connection):
    """
    Create a table that stores one record per unique
    feature signature.
    """

    connection.execute("""
        CREATE TABLE groups (
            signature TEXT PRIMARY KEY,
            first_binary TEXT,
            first_family TEXT,
            row_count INTEGER DEFAULT 1,
            binary_conflict INTEGER DEFAULT 0,
            family_conflict INTEGER DEFAULT 0,
            example_features TEXT
        )
    """)

    connection.commit()


# ============================================================
# MAIN INVESTIGATION
# ============================================================

def investigate_dataset(dataset_config):

    dataset_name = dataset_config["name"]
    archive_path = DATASET_ROOT / dataset_config["archive"]
    expected_csv = dataset_config["csv"]

    print("\n" + "=" * 65)
    print(f"INVESTIGATING: {dataset_name}")
    print("=" * 65)

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Archive not found: {archive_path}"
        )

    # --------------------------------------------------------
    # Create a unique temporary SQLite database.
    # This avoids PermissionError from previously locked files.
    # --------------------------------------------------------

    fd, temp_path = tempfile.mkstemp(
        prefix=f"temp_{dataset_name}_",
        suffix=".sqlite",
        dir=REPORT_DIR,
    )

    os.close(fd)

    db_path = Path(temp_path)
    connection = None

    try:

        connection = sqlite3.connect(str(db_path))
        create_database(connection)

        # ----------------------------------------------------
        # Open the CSV directly from the ZIP archive.
        # ----------------------------------------------------

        with zipfile.ZipFile(archive_path, "r") as archive:

            csv_member = find_csv_member(
                archive,
                expected_csv
            )

            print(f"Archive: {archive_path.name}")
            print(f"CSV file: {csv_member}")

            with archive.open(csv_member) as csv_file:

                reader = pd.read_csv(
                    csv_file,
                    dtype=str,
                    keep_default_na=False,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                )

                total_rows = 0
                feature_columns = None
                binary_column = None
                family_column = None

                for chunk_number, chunk in enumerate(reader, start=1):

                    if feature_columns is None:

                        columns = list(chunk.columns)

                        binary_column, family_column = (
                            determine_label_columns(columns)
                        )

                        label_columns = {
                            binary_column,
                        }

                        if family_column is not None:
                            label_columns.add(family_column)

                        feature_columns = [
                            column
                            for column in columns
                            if column not in label_columns
                        ]

                        if not feature_columns:
                            raise ValueError(
                                "No feature columns were found."
                            )

                        print(
                            f"Binary label: {binary_column}"
                        )

                        print(
                            f"Family label: {family_column}"
                        )

                        print(
                            f"Feature columns: {len(feature_columns)}"
                        )

                    # ----------------------------------------
                    # Generate a signature from feature values.
                    # Labels are deliberately excluded.
                    # ----------------------------------------

                    feature_data = (
                        chunk[feature_columns]
                        .astype("string")
                        .fillna("")
                    )

                    hashes = pd.util.hash_pandas_object(
                        feature_data,
                        index=False,
                    )

                    signatures = hashes.map(
                        lambda value: format(int(value), "016x")
                    )

                    binary_values = (
                        chunk[binary_column]
                        .map(normalize_label)
                    )

                    if family_column is not None:
                        family_values = (
                            chunk[family_column]
                            .map(normalize_label)
                        )
                    else:
                        family_values = pd.Series(
                            [""] * len(chunk),
                            index=chunk.index,
                        )

                    # ----------------------------------------
                    # Keep a small feature sample for examples.
                    # ----------------------------------------

                    sample_columns = feature_columns[:8]

                    feature_samples = (
                        chunk[sample_columns]
                        .to_dict(orient="records")
                    )

                    records = []

                    for signature, binary, family, sample in zip(
                        signatures,
                        binary_values,
                        family_values,
                        feature_samples,
                    ):

                        records.append((
                            signature,
                            binary,
                            family,
                            json.dumps(
                                sample,
                                ensure_ascii=False,
                            ),
                        ))

                    # ----------------------------------------
                    # Insert or update signature groups.
                    # ----------------------------------------

                    connection.executemany(
                        """
                        INSERT INTO groups (
                            signature,
                            first_binary,
                            first_family,
                            row_count,
                            binary_conflict,
                            family_conflict,
                            example_features
                        )
                        VALUES (?, ?, ?, 1, 0, 0, ?)

                        ON CONFLICT(signature)
                        DO UPDATE SET

                            row_count =
                                groups.row_count + 1,

                            binary_conflict =
                                CASE
                                    WHEN
                                        groups.first_binary != excluded.first_binary
                                        AND groups.first_binary != ''
                                        AND excluded.first_binary != ''
                                    THEN 1
                                    ELSE groups.binary_conflict
                                END,

                            family_conflict =
                                CASE
                                    WHEN
                                        groups.first_family != excluded.first_family
                                        AND groups.first_family != ''
                                        AND excluded.first_family != ''
                                    THEN 1
                                    ELSE groups.family_conflict
                                END
                        """,
                        records,
                    )

                    connection.commit()

                    total_rows += len(chunk)

                    print(
                        f"Processed chunk {chunk_number:,} "
                        f"| Rows processed: {total_rows:,}"
                    )

        # ----------------------------------------------------
        # Calculate investigation results.
        # ----------------------------------------------------

        result = connection.execute("""
            SELECT
                COUNT(*) AS unique_signatures,

                SUM(
                    CASE
                        WHEN row_count > 1 THEN 1
                        ELSE 0
                    END
                ) AS repeated_feature_groups,

                SUM(
                    CASE
                        WHEN binary_conflict = 1 THEN 1
                        ELSE 0
                    END
                ) AS binary_conflict_groups,

                SUM(
                    CASE
                        WHEN
                            binary_conflict = 0
                            AND family_conflict = 1
                        THEN 1
                        ELSE 0
                    END
                ) AS family_only_conflict_groups,

                SUM(
                    CASE
                        WHEN
                            binary_conflict = 1
                            OR family_conflict = 1
                        THEN 1
                        ELSE 0
                    END
                ) AS all_conflict_groups

            FROM groups
        """).fetchone()

        (
            unique_signatures,
            repeated_feature_groups,
            binary_conflict_groups,
            family_only_conflict_groups,
            all_conflict_groups,
        ) = result

        unique_signatures = unique_signatures or 0
        repeated_feature_groups = repeated_feature_groups or 0
        binary_conflict_groups = binary_conflict_groups or 0
        family_only_conflict_groups = family_only_conflict_groups or 0
        all_conflict_groups = all_conflict_groups or 0

        repeated_rows = total_rows - unique_signatures

        # ----------------------------------------------------
        # Extract conflict examples.
        # ----------------------------------------------------

        examples = connection.execute("""
            SELECT
                signature,
                first_binary,
                first_family,
                row_count,
                binary_conflict,
                family_conflict,
                example_features

            FROM groups

            WHERE
                binary_conflict = 1
                OR family_conflict = 1

            ORDER BY
                binary_conflict DESC,
                family_conflict DESC,
                row_count DESC

            LIMIT ?
        """, (MAX_EXAMPLES_PER_DATASET,)).fetchall()

        example_records = []

        for example in examples:

            example_records.append({
                "dataset": dataset_name,
                "feature_signature": example[0],
                "first_binary_label": example[1],
                "first_family_label": example[2],
                "rows_in_group": example[3],
                "binary_conflict": bool(example[4]),
                "family_conflict": bool(example[5]),
                "example_features": example[6],
            })

        # ----------------------------------------------------
        # Build dataset summary.
        # ----------------------------------------------------

        summary = {
            "dataset": dataset_name,
            "archive": archive_path.name,
            "csv_file": expected_csv,
            "total_rows": total_rows,
            "feature_count": len(feature_columns),
            "binary_label_column": binary_column,
            "family_label_column": family_column,
            "unique_feature_signatures": unique_signatures,
            "repeated_feature_groups": repeated_feature_groups,
            "repeated_rows": repeated_rows,
            "binary_conflict_groups": binary_conflict_groups,
            "family_only_conflict_groups": family_only_conflict_groups,
            "all_conflict_groups": all_conflict_groups,
        }

        print("\nRESULTS")
        print("-" * 45)

        for key, value in summary.items():
            print(f"{key}: {value}")

        return summary, example_records

    finally:

        # Close SQLite before deleting its temporary file.
        if connection is not None:
            connection.close()

        # Remove only this run's temporary database.
        db_path.unlink(missing_ok=True)


# ============================================================
# RUN ALL DATASETS
# ============================================================

def main():

    all_summaries = []
    all_examples = []

    for dataset_config in DATASETS:

        try:

            summary, examples = investigate_dataset(
                dataset_config
            )

            all_summaries.append(summary)
            all_examples.extend(examples)

        except Exception as error:

            print("\nERROR")
            print(f"Dataset: {dataset_config['name']}")
            print(f"Reason: {error}")

            all_summaries.append({
                "dataset": dataset_config["name"],
                "error": str(error),
            })

    # --------------------------------------------------------
    # Save summary CSV.
    # --------------------------------------------------------

    summary_df = pd.DataFrame(all_summaries)

    summary_path = (
        REPORT_DIR
        / "conflicting_label_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Save conflict examples CSV.
    # --------------------------------------------------------

    examples_path = (
        REPORT_DIR
        / "conflicting_label_examples.csv"
    )

    examples_df = pd.DataFrame(all_examples)

    examples_df.to_csv(
        examples_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Save JSON report.
    # --------------------------------------------------------

    json_path = (
        REPORT_DIR
        / "conflicting_label_investigation.json"
    )

    report = {
        "investigation": (
            "Feature-signature-based label conflict investigation"
        ),
        "method": {
            "signature": (
                "Hash of all feature columns, excluding label columns."
            ),
            "binary_conflict": (
                "Identical feature signatures with different "
                "non-empty binary labels."
            ),
            "family_only_conflict": (
                "Identical feature signatures with different "
                "non-empty family labels but no binary conflict."
            ),
            "data_modification": False,
        },
        "datasets": all_summaries,
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Final output.
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("INVESTIGATION COMPLETED")
    print("=" * 65)

    print(f"\nSummary: {summary_path}")
    print(f"Examples: {examples_path}")
    print(f"JSON report: {json_path}")

    print("\nNo original dataset files were modified.")


if __name__ == "__main__":
    main() 
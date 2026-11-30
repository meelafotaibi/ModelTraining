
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

REPORT_DIR = (
    ROOT
    / "reports"
    / "deep_conflicting_label_investigation"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASETS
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

# Maximum number of conflict groups exported per dataset
MAX_BINARY_GROUPS = 100
MAX_FAMILY_GROUPS = 100

# Number of feature columns included in example output
FEATURE_SAMPLE_COLUMNS = 10


# ============================================================
# HELPERS
# ============================================================

def find_csv_member(archive, expected_csv):

    for member in archive.namelist():

        if Path(member).name.lower() == expected_csv.lower():
            return member

    raise FileNotFoundError(
        f"{expected_csv} was not found in the ZIP archive."
    )


def normalize_labels(series):

    return (
        series
        .astype("string")
        .fillna("")
        .str.strip()
    )


def identify_label_columns(columns):

    if "target-class" in columns:
        binary_column = "target-class"
    elif "target" in columns:
        binary_column = "target"
    else:
        raise ValueError("Binary target column not found.")

    if "target-class-name" in columns:
        family_column = "target-class-name"
    elif "target" in columns and binary_column != "target":
        family_column = "target"
    else:
        family_column = None

    return binary_column, family_column


def create_tables(connection):

    connection.execute("""
        CREATE TABLE signature_groups (
            signature TEXT PRIMARY KEY,
            row_count INTEGER NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE label_combinations (
            signature TEXT NOT NULL,
            binary_label TEXT NOT NULL,
            family_label TEXT NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (
                signature,
                binary_label,
                family_label
            )
        )
    """)

    connection.commit()


def get_signature_stats(connection):

    query = """
        WITH label_stats AS (

            SELECT
                signature,

                COUNT(
                    DISTINCT NULLIF(binary_label, '')
                ) AS binary_count,

                COUNT(
                    DISTINCT NULLIF(family_label, '')
                ) AS family_count

            FROM label_combinations
            GROUP BY signature
        )

        SELECT
            COUNT(*) AS unique_signatures,

            SUM(
                CASE
                    WHEN g.row_count > 1 THEN 1
                    ELSE 0
                END
            ) AS repeated_groups,

            SUM(
                CASE
                    WHEN l.binary_count > 1 THEN 1
                    ELSE 0
                END
            ) AS binary_conflict_groups,

            SUM(
                CASE
                    WHEN
                        l.binary_count <= 1
                        AND l.family_count > 1
                    THEN 1
                    ELSE 0
                END
            ) AS family_only_conflict_groups,

            SUM(
                CASE
                    WHEN
                        l.binary_count > 1
                        OR l.family_count > 1
                    THEN 1
                    ELSE 0
                END
            ) AS all_conflict_groups

        FROM signature_groups g

        JOIN label_stats l
            ON g.signature = l.signature
    """

    return connection.execute(query).fetchone()


def get_conflict_signatures(
    connection,
    conflict_type,
    limit
):

    if conflict_type == "binary":

        condition = "l.binary_count > 1"

    else:

        condition = """
            l.binary_count <= 1
            AND l.family_count > 1
        """

    query = f"""
        WITH label_stats AS (

            SELECT
                signature,

                COUNT(
                    DISTINCT NULLIF(binary_label, '')
                ) AS binary_count,

                COUNT(
                    DISTINCT NULLIF(family_label, '')
                ) AS family_count

            FROM label_combinations
            GROUP BY signature
        )

        SELECT
            g.signature,
            g.row_count

        FROM signature_groups g

        JOIN label_stats l
            ON g.signature = l.signature

        WHERE {condition}

        ORDER BY g.row_count DESC

        LIMIT ?
    """

    return connection.execute(
        query,
        (limit,)
    ).fetchall()


def get_label_combinations(connection, signature):

    query = """
        SELECT
            binary_label,
            family_label,
            occurrences

        FROM label_combinations

        WHERE signature = ?

        ORDER BY occurrences DESC
    """

    return connection.execute(
        query,
        (signature,)
    ).fetchall()


# ============================================================
# DATASET INVESTIGATION
# ============================================================

def investigate_dataset(config):

    name = config["name"]

    archive_path = DATASET_ROOT / config["archive"]
    expected_csv = config["csv"]

    print("\n" + "=" * 70)
    print(f"DEEP INVESTIGATION: {name}")
    print("=" * 70)

    if not archive_path.exists():
        raise FileNotFoundError(archive_path)

    fd, temp_path = tempfile.mkstemp(
        prefix=f"deep_{name}_",
        suffix=".sqlite",
        dir=REPORT_DIR,
    )

    os.close(fd)

    db_path = Path(temp_path)
    connection = None

    try:

        connection = sqlite3.connect(str(db_path))
        create_tables(connection)

        total_rows = 0
        feature_columns = None
        binary_column = None
        family_column = None
        sample_columns = None

        # ----------------------------------------------------
        # FIRST PASS:
        # Count all feature signatures and label combinations.
        # ----------------------------------------------------

        with zipfile.ZipFile(archive_path, "r") as archive:

            csv_member = find_csv_member(
                archive,
                expected_csv
            )

            print(f"CSV: {csv_member}")

            with archive.open(csv_member) as csv_file:

                reader = pd.read_csv(
                    csv_file,
                    dtype=str,
                    keep_default_na=False,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                )

                for chunk_number, chunk in enumerate(
                    reader,
                    start=1
                ):

                    if feature_columns is None:

                        binary_column, family_column = (
                            identify_label_columns(
                                chunk.columns
                            )
                        )

                        label_columns = {binary_column}

                        if family_column is not None:
                            label_columns.add(family_column)

                        feature_columns = [
                            col
                            for col in chunk.columns
                            if col not in label_columns
                        ]

                        sample_columns = feature_columns[
                            :FEATURE_SAMPLE_COLUMNS
                        ]

                        print(
                            f"Binary label: {binary_column}"
                        )

                        print(
                            f"Family label: {family_column}"
                        )

                        print(
                            f"Feature columns: {len(feature_columns)}"
                        )

                    # Create feature signatures.
                    feature_data = (
                        chunk[feature_columns]
                        .astype("string")
                        .fillna("")
                    )

                    signatures = (
                        pd.util.hash_pandas_object(
                            feature_data,
                            index=False,
                        )
                        .map(
                            lambda value: format(
                                int(value),
                                "016x"
                            )
                        )
                    )

                    binary_values = normalize_labels(
                        chunk[binary_column]
                    )

                    if family_column is not None:

                        family_values = normalize_labels(
                            chunk[family_column]
                        )

                    else:

                        family_values = pd.Series(
                            [""] * len(chunk),
                            index=chunk.index,
                        )

                    work = pd.DataFrame({
                        "signature": signatures.to_numpy(),
                        "binary_label": binary_values.to_numpy(),
                        "family_label": family_values.to_numpy(),
                    })

                    # Count occurrences per signature.
                    group_counts = (
                        work.groupby(
                            "signature",
                            sort=False
                        )
                        .size()
                    )

                    connection.executemany(
                        """
                        INSERT INTO signature_groups (
                            signature,
                            row_count
                        )
                        VALUES (?, ?)

                        ON CONFLICT(signature)
                        DO UPDATE SET
                            row_count =
                                row_count + excluded.row_count
                        """,
                        [
                            (str(sig), int(count))
                            for sig, count in group_counts.items()
                        ],
                    )

                    # Count each distinct label combination.
                    combination_counts = (
                        work.groupby(
                            [
                                "signature",
                                "binary_label",
                                "family_label",
                            ],
                            sort=False,
                            dropna=False,
                        )
                        .size()
                    )

                    connection.executemany(
                        """
                        INSERT INTO label_combinations (
                            signature,
                            binary_label,
                            family_label,
                            occurrences
                        )
                        VALUES (?, ?, ?, ?)

                        ON CONFLICT(
                            signature,
                            binary_label,
                            family_label
                        )
                        DO UPDATE SET
                            occurrences =
                                occurrences + excluded.occurrences
                        """,
                        [
                            (
                                str(index[0]),
                                str(index[1]),
                                str(index[2]),
                                int(count),
                            )
                            for index, count
                            in combination_counts.items()
                        ],
                    )

                    connection.commit()

                    total_rows += len(chunk)

                    print(
                        f"Chunk {chunk_number}: "
                        f"{total_rows:,} rows processed"
                    )

        # ----------------------------------------------------
        # GET SUMMARY
        # ----------------------------------------------------

        stats = get_signature_stats(connection)

        (
            unique_signatures,
            repeated_groups,
            binary_conflicts,
            family_conflicts,
            all_conflicts,
        ) = stats

        summary = {
            "dataset": name,
            "total_rows": total_rows,
            "feature_count": len(feature_columns),
            "unique_signatures": unique_signatures or 0,
            "repeated_groups": repeated_groups or 0,
            "repeated_rows": total_rows - (unique_signatures or 0),
            "binary_conflict_groups": binary_conflicts or 0,
            "family_only_conflict_groups": family_conflicts or 0,
            "all_conflict_groups": all_conflicts or 0,
        }

        print("\nSUMMARY")

        for key, value in summary.items():
            print(f"{key}: {value}")

        # ----------------------------------------------------
        # SELECT CONFLICT GROUPS FOR DETAILED EXPORT
        # ----------------------------------------------------

        binary_groups = get_conflict_signatures(
            connection,
            "binary",
            MAX_BINARY_GROUPS,
        )

        family_groups = get_conflict_signatures(
            connection,
            "family",
            MAX_FAMILY_GROUPS,
        )

        selected = {}

        for signature, row_count in binary_groups:

            selected[signature] = {
                "type": "binary",
                "row_count": row_count,
            }

        for signature, row_count in family_groups:

            if signature not in selected:

                selected[signature] = {
                    "type": "family_only",
                    "row_count": row_count,
                }

        # ----------------------------------------------------
        # SECOND PASS:
        # Recover feature examples for selected signatures.
        # ----------------------------------------------------

        selected_signatures = set(selected.keys())
        feature_examples = {}

        if selected_signatures:

            print(
                "\nRecovering feature examples for "
                f"{len(selected_signatures)} conflict groups..."
            )

            with zipfile.ZipFile(archive_path, "r") as archive:

                csv_member = find_csv_member(
                    archive,
                    expected_csv
                )

                with archive.open(csv_member) as csv_file:

                    reader = pd.read_csv(
                        csv_file,
                        dtype=str,
                        keep_default_na=False,
                        chunksize=CHUNK_SIZE,
                        low_memory=False,
                    )

                    for chunk in reader:

                        feature_data = (
                            chunk[feature_columns]
                            .astype("string")
                            .fillna("")
                        )

                        signatures = (
                            pd.util.hash_pandas_object(
                                feature_data,
                                index=False,
                            )
                            .map(
                                lambda value: format(
                                    int(value),
                                    "016x"
                                )
                            )
                        )

                        matches = signatures.isin(
                            selected_signatures
                        )

                        if not matches.any():
                            continue

                        matched_rows = chunk.loc[matches]

                        matched_signatures = signatures.loc[
                            matches
                        ]

                        for index, row in matched_rows.iterrows():

                            signature = matched_signatures.loc[index]

                            if signature not in feature_examples:

                                feature_examples[signature] = {
                                    col: str(row[col])
                                    for col in sample_columns
                                }

                        if (
                            len(feature_examples)
                            == len(selected_signatures)
                        ):
                            break

        # ----------------------------------------------------
        # EXPORT DETAILED LABEL COMBINATIONS
        # ----------------------------------------------------

        detail_records = []

        for signature, info in selected.items():

            combinations = get_label_combinations(
                connection,
                signature,
            )

            sample = feature_examples.get(
                signature,
                {}
            )

            for binary, family, occurrences in combinations:

                record = {
                    "dataset": name,
                    "conflict_type": info["type"],
                    "feature_signature": signature,
                    "group_total_rows": info["row_count"],
                    "binary_label": binary,
                    "family_label": family,
                    "label_combination_occurrences": occurrences,
                    "feature_example": json.dumps(
                        sample,
                        ensure_ascii=False,
                    ),
                }

                detail_records.append(record)

        print(
            f"\nExported conflict groups: {len(selected)}"
        )

        print(
            f"Exported label combinations: {len(detail_records)}"
        )

        return summary, detail_records

    finally:

        if connection is not None:
            connection.close()

        db_path.unlink(missing_ok=True)


# ============================================================
# MAIN
# ============================================================

def main():

    summaries = []
    all_details = []

    for config in DATASETS:

        try:

            summary, details = investigate_dataset(config)

            summaries.append(summary)
            all_details.extend(details)

        except Exception as error:

            print("\nERROR")
            print(f"Dataset: {config['name']}")
            print(f"Reason: {error}")

            summaries.append({
                "dataset": config["name"],
                "error": str(error),
            })

    # --------------------------------------------------------
    # SUMMARY CSV
    # --------------------------------------------------------

    summary_path = (
        REPORT_DIR
        / "deep_conflict_summary.csv"
    )

    pd.DataFrame(summaries).to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # DETAILED LABEL COMBINATIONS CSV
    # --------------------------------------------------------

    details_path = (
        REPORT_DIR
        / "deep_conflict_details.csv"
    )

    pd.DataFrame(all_details).to_csv(
        details_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # JSON REPORT
    # --------------------------------------------------------

    json_path = (
        REPORT_DIR
        / "deep_conflict_investigation.json"
    )

    report = {
        "purpose": (
            "Identify all distinct binary and family labels "
            "within repeated feature-signature groups."
        ),
        "method": {
            "signature_method": (
                "64-bit pandas hash of feature columns."
            ),
            "labels_excluded_from_signature": True,
            "original_data_modified": False,
            "export_limit_per_dataset": {
                "binary_conflict_groups": MAX_BINARY_GROUPS,
                "family_only_conflict_groups": MAX_FAMILY_GROUPS,
            },
        },
        "datasets": summaries,
        "exported_detail_records": len(all_details),
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 70)
    print("DEEP INVESTIGATION COMPLETED")
    print("=" * 70)

    print(f"Summary: {summary_path}")
    print(f"Details: {details_path}")
    print(f"JSON: {json_path}")

    print("\nOriginal dataset files were not modified.")


if __name__ == "__main__":
    main()

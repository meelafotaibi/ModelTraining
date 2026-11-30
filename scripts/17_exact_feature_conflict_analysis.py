
from pathlib import Path
import zipfile
import sqlite3
import tempfile
import json
import os

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
)

REPORT_DIR = ROOT / "reports" / "exact_feature_conflict_analysis"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# ENGINEERED DATASETS
# ============================================================

DATASETS = [
    {
        "name": "drift-engineered",
        "archive": "dataset-drift.zip",
        "csv": "dataset-drift-engineered.csv",
    },
    {
        "name": "imbalanced-5-engineered",
        "archive": "dataset-imbalanced-5.zip",
        "csv": "dataset-imbalanced-5-engineered.csv",
    },
    {
        "name": "imbalanced-10-engineered",
        "archive": "dataset-imbalanced-10.zip",
        "csv": "dataset-imbalanced-10-engineered.csv",
    },
]

CHUNK_SIZE = 50_000
MAX_BINARY_GROUPS = 100
MAX_FAMILY_GROUPS = 100


# ============================================================
# HELPERS
# ============================================================

def find_csv_member(archive, expected_csv):

    for member in archive.namelist():
        if Path(member).name.lower() == expected_csv.lower():
            return member

    raise FileNotFoundError(
        f"CSV not found in ZIP: {expected_csv}"
    )


def normalize(series):

    return (
        series.astype("string")
        .fillna("")
        .str.strip()
    )


def identify_labels(columns):

    if "target-class" not in columns:
        raise ValueError("target-class column not found")

    binary = "target-class"

    if "target-class-name" in columns:
        family = "target-class-name"
    elif "target" in columns:
        family = "target"
    else:
        family = None

    return binary, family


def create_tables(connection):

    connection.execute("""
        CREATE TABLE feature_groups (
            feature_key TEXT PRIMARY KEY,
            feature_values TEXT NOT NULL,
            row_count INTEGER NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE label_combinations (
            feature_key TEXT NOT NULL,
            binary_label TEXT NOT NULL,
            family_label TEXT NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (
                feature_key,
                binary_label,
                family_label
            )
        )
    """)

    connection.commit()


def get_statistics(connection):

    query = """
        WITH label_stats AS (
            SELECT
                feature_key,

                COUNT(
                    DISTINCT NULLIF(binary_label, '')
                ) AS binary_count,

                COUNT(
                    DISTINCT NULLIF(family_label, '')
                ) AS family_count

            FROM label_combinations
            GROUP BY feature_key
        )

        SELECT
            COUNT(*) AS unique_feature_groups,

            SUM(
                CASE WHEN g.row_count > 1
                THEN 1 ELSE 0 END
            ) AS repeated_groups,

            SUM(
                CASE WHEN l.binary_count > 1
                THEN 1 ELSE 0 END
            ) AS binary_conflict_groups,

            SUM(
                CASE
                    WHEN l.binary_count <= 1
                     AND l.family_count > 1
                    THEN 1 ELSE 0
                END
            ) AS family_only_conflict_groups,

            SUM(
                CASE
                    WHEN l.binary_count > 1
                      OR l.family_count > 1
                    THEN 1 ELSE 0
                END
            ) AS all_conflict_groups

        FROM feature_groups g
        JOIN label_stats l
          ON g.feature_key = l.feature_key
    """

    return connection.execute(query).fetchone()


def select_conflict_groups(connection, conflict_type, limit):

    if conflict_type == "binary":
        condition = "binary_count > 1"
    else:
        condition = "binary_count <= 1 AND family_count > 1"

    query = f"""
        WITH label_stats AS (
            SELECT
                feature_key,

                COUNT(
                    DISTINCT NULLIF(binary_label, '')
                ) AS binary_count,

                COUNT(
                    DISTINCT NULLIF(family_label, '')
                ) AS family_count

            FROM label_combinations
            GROUP BY feature_key
        )

        SELECT
            g.feature_key,
            g.row_count,
            g.feature_values

        FROM feature_groups g
        JOIN label_stats l
          ON g.feature_key = l.feature_key

        WHERE {condition}

        ORDER BY g.row_count DESC

        LIMIT ?
    """

    return connection.execute(query, (limit,)).fetchall()


# ============================================================
# INVESTIGATE ONE DATASET
# ============================================================

def investigate(config):

    name = config["name"]
    archive_path = DATASET_ROOT / config["archive"]

    print("\n" + "=" * 70)
    print(f"EXACT FEATURE INVESTIGATION: {name}")
    print("=" * 70)

    if not archive_path.exists():
        raise FileNotFoundError(archive_path)

    fd, temp_path = tempfile.mkstemp(
        prefix=f"exact_{name}_",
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

        # ----------------------------------------------------
        # PASS 1: Exact feature-value grouping
        # ----------------------------------------------------

        with zipfile.ZipFile(archive_path, "r") as archive:

            csv_member = find_csv_member(
                archive,
                config["csv"],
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
                    start=1,
                ):

                    if feature_columns is None:

                        binary_column, family_column = (
                            identify_labels(chunk.columns)
                        )

                        label_columns = {binary_column}

                        if family_column:
                            label_columns.add(family_column)

                        feature_columns = [
                            col for col in chunk.columns
                            if col not in label_columns
                        ]

                        print(f"Binary label: {binary_column}")
                        print(f"Family label: {family_column}")
                        print(f"Feature columns: {len(feature_columns)}")

                    features = (
                        chunk[feature_columns]
                        .astype("string")
                        .fillna("")
                    )

                    # Canonical JSON of ALL feature values.
                    # Exact string comparison, not a 64-bit hash.
                    feature_keys = features.apply(
                        lambda row: json.dumps(
                            row.tolist(),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        axis=1,
                    )

                    binary_values = normalize(
                        chunk[binary_column]
                    )

                    if family_column:
                        family_values = normalize(
                            chunk[family_column]
                        )
                    else:
                        family_values = pd.Series(
                            [""] * len(chunk),
                            index=chunk.index,
                        )

                    work = pd.DataFrame({
                        "feature_key": feature_keys.to_numpy(),
                        "binary_label": binary_values.to_numpy(),
                        "family_label": family_values.to_numpy(),
                    })

                    # Store each unique exact feature combination.
                    unique_features = (
                        work[["feature_key"]]
                        .drop_duplicates()
                    )

                    feature_records = []

                    for key in unique_features["feature_key"]:

                        values = json.loads(key)

                        feature_records.append((
                            key,
                            json.dumps(
                                dict(zip(feature_columns, values)),
                                ensure_ascii=False,
                            ),
                            int(
                                (work["feature_key"] == key).sum()
                            ),
                        ))

                    # More efficient grouped count for this chunk.
                    feature_counts = (
                        work.groupby("feature_key", sort=False)
                        .size()
                    )

                    feature_records = [
                        (
                            key,
                            json.dumps(
                                dict(zip(
                                    feature_columns,
                                    json.loads(key)
                                )),
                                ensure_ascii=False,
                            ),
                            int(count),
                        )
                        for key, count in feature_counts.items()
                    ]

                    connection.executemany(
                        """
                        INSERT INTO feature_groups (
                            feature_key,
                            feature_values,
                            row_count
                        )
                        VALUES (?, ?, ?)

                        ON CONFLICT(feature_key)
                        DO UPDATE SET
                            row_count =
                                row_count + excluded.row_count
                        """,
                        feature_records,
                    )

                    combinations = (
                        work.groupby(
                            [
                                "feature_key",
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
                            feature_key,
                            binary_label,
                            family_label,
                            occurrences
                        )
                        VALUES (?, ?, ?, ?)

                        ON CONFLICT(
                            feature_key,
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
                            for index, count in combinations.items()
                        ],
                    )

                    connection.commit()

                    total_rows += len(chunk)

                    print(
                        f"Chunk {chunk_number}: "
                        f"{total_rows:,} rows processed"
                    )

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        stats = get_statistics(connection)

        (
            unique_groups,
            repeated_groups,
            binary_conflicts,
            family_conflicts,
            all_conflicts,
        ) = stats

        summary = {
            "dataset": name,
            "total_rows": total_rows,
            "feature_count": len(feature_columns),
            "unique_exact_feature_groups": unique_groups or 0,
            "repeated_groups": repeated_groups or 0,
            "repeated_rows": total_rows - (unique_groups or 0),
            "binary_conflict_groups": binary_conflicts or 0,
            "family_only_conflict_groups": family_conflicts or 0,
            "all_conflict_groups": all_conflicts or 0,
        }

        print("\nSUMMARY")

        for key, value in summary.items():
            print(f"{key}: {value}")

        # ----------------------------------------------------
        # SELECT TOP CONFLICT GROUPS
        # ----------------------------------------------------

        binary_groups = select_conflict_groups(
            connection,
            "binary",
            MAX_BINARY_GROUPS,
        )

        family_groups = select_conflict_groups(
            connection,
            "family",
            MAX_FAMILY_GROUPS,
        )

        selected = {}

        for key, count, feature_json in binary_groups:

            selected[key] = {
                "conflict_type": "binary",
                "group_total_rows": count,
                "feature_values": json.loads(feature_json),
            }

        for key, count, feature_json in family_groups:

            if key not in selected:

                selected[key] = {
                    "conflict_type": "family_only",
                    "group_total_rows": count,
                    "feature_values": json.loads(feature_json),
                }

        # ----------------------------------------------------
        # EXPORT ALL LABEL COMBINATIONS FOR SELECTED GROUPS
        # ----------------------------------------------------

        detail_records = []

        for key, info in selected.items():

            combinations = connection.execute(
                """
                SELECT
                    binary_label,
                    family_label,
                    occurrences

                FROM label_combinations

                WHERE feature_key = ?

                ORDER BY occurrences DESC
                """,
                (key,),
            ).fetchall()

            feature_values = info["feature_values"]

            for binary, family, occurrences in combinations:

                record = {
                    "dataset": name,
                    "conflict_type": info["conflict_type"],
                    "group_total_rows": info["group_total_rows"],
                    "binary_label": binary,
                    "family_label": family,
                    "label_combination_occurrences": occurrences,
                }

                # Include EVERY feature as a separate CSV column.
                record.update(feature_values)

                detail_records.append(record)

        print(f"\nSelected exact conflict groups: {len(selected)}")
        print(f"Label-combination records: {len(detail_records)}")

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

            summary, details = investigate(config)

            summaries.append(summary)
            all_details.extend(details)

        except Exception as error:

            print("\nERROR")
            print(f"Dataset: {config['name']}")
            print(error)

            summaries.append({
                "dataset": config["name"],
                "error": str(error),
            })

    summary_path = REPORT_DIR / "exact_conflict_summary.csv"
    details_path = REPORT_DIR / "exact_conflict_details.csv"
    json_path = REPORT_DIR / "exact_conflict_report.json"

    pd.DataFrame(summaries).to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(all_details).to_csv(
        details_path,
        index=False,
        encoding="utf-8-sig",
    )

    report = {
        "purpose": (
            "Exact comparison of all engineered feature values "
            "inside repeated feature groups."
        ),
        "method": (
            "Canonical JSON serialization of every feature value. "
            "Full serialized feature vectors are used as SQLite keys; "
            "no 64-bit hash is used for grouping."
        ),
        "original_data_modified": False,
        "max_binary_groups_per_dataset": MAX_BINARY_GROUPS,
        "max_family_groups_per_dataset": MAX_FAMILY_GROUPS,
        "datasets": summaries,
        "exported_detail_records": len(all_details),
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 70)
    print("EXACT FEATURE INVESTIGATION COMPLETED")
    print("=" * 70)

    print(f"Summary: {summary_path}")
    print(f"Details: {details_path}")
    print(f"JSON: {json_path}")

    print("\nOriginal dataset files were not modified.")


if __name__ == "__main__":
    main()


from pathlib import Path
import zipfile
import sqlite3
import json
import tempfile
from collections import Counter

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
)

REPORT_DIR = ROOT / "reports" / "duplicate_removal_impact"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000


# ============================================================
# DATASET CONFIGURATION
# ============================================================

DATASETS = [
    {
        "name": "drift-engineered",
        "zip": "dataset-drift.zip",
        "csv": "dataset-drift-engineered.csv",
        "family_label": "target",
    },
    {
        "name": "drift-fasttext",
        "zip": "dataset-drift.zip",
        "csv": "dataset-drift-fasttext.csv",
        "family_label": "target-class-name",
    },
    {
        "name": "drift-all",
        "zip": "dataset-drift.zip",
        "csv": "dataset-drift-all.csv",
        "family_label": "target-class-name",
    },
    {
        "name": "imbalanced-5-engineered",
        "zip": "dataset-imbalanced-5.zip",
        "csv": "dataset-imbalanced-5-engineered.csv",
        "family_label": "target-class-name",
    },
    {
        "name": "imbalanced-5-fasttext",
        "zip": "dataset-imbalanced-5.zip",
        "csv": "dataset-imbalanced-5-fasttext.csv",
        "family_label": "target-class-name",
    },
    {
        "name": "imbalanced-10-engineered",
        "zip": "dataset-imbalanced-10.zip",
        "csv": "dataset-imbalanced-10-engineered.csv",
        "family_label": "target-class-name",
    },
    {
        "name": "imbalanced-10-fasttext",
        "zip": "dataset-imbalanced-10.zip",
        "csv": "dataset-imbalanced-10-fasttext.csv",
        "family_label": "target-class-name",
    },
]


# ============================================================
# HELPERS
# ============================================================

def normalize_label(series):
    return (
        series.astype("string")
        .fillna("<NA>")
        .str.strip()
        .str.lower()
    )


def hash_frame(frame):
    """
    Creates a stable 64-bit row signature using pandas.
    Hashes are used for grouping, not for modifying data.
    """
    return (
        pd.util.hash_pandas_object(
            frame,
            index=False,
            categorize=True
        )
        .astype("uint64")
        .map(lambda value: format(int(value), "016x"))
    )


def create_database(connection):
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE exact_rows (
            row_hash TEXT PRIMARY KEY,
            binary_label TEXT NOT NULL,
            family_label TEXT NOT NULL,
            occurrences INTEGER NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE feature_groups (
            signature TEXT PRIMARY KEY,
            total_rows INTEGER NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE feature_label_combos (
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


def upsert_exact_rows(connection, aggregated):
    connection.executemany("""
        INSERT INTO exact_rows (
            row_hash,
            binary_label,
            family_label,
            occurrences
        )
        VALUES (?, ?, ?, ?)
        ON CONFLICT(row_hash)
        DO UPDATE SET
            occurrences = occurrences + excluded.occurrences
    """, aggregated)


def upsert_feature_groups(connection, aggregated):
    connection.executemany("""
        INSERT INTO feature_groups (
            signature,
            total_rows
        )
        VALUES (?, ?)
        ON CONFLICT(signature)
        DO UPDATE SET
            total_rows = total_rows + excluded.total_rows
    """, aggregated)


def upsert_label_combos(connection, aggregated):
    connection.executemany("""
        INSERT INTO feature_label_combos (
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
            occurrences = occurrences + excluded.occurrences
    """, aggregated)


# ============================================================
# MAIN ANALYSIS
# ============================================================

def analyze_dataset(config, temp_dir):

    name = config["name"]
    zip_name = config["zip"]
    csv_name = config["csv"]
    family_col = config["family_label"]

    zip_path = DATASET_ROOT / zip_name

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    print("\n" + "=" * 70)
    print(f"DUPLICATE IMPACT ANALYSIS: {name}")
    print("=" * 70)

    db_path = Path(temp_dir) / f"{name}.sqlite"

    connection = sqlite3.connect(db_path)
    create_database(connection)

    total_rows = 0
    total_columns = None

    binary_before = Counter()
    family_before = Counter()

    required_labels = {"target-class", family_col}

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:

            if csv_name not in archive.namelist():
                raise FileNotFoundError(
                    f"{csv_name} not found inside {zip_name}"
                )

            with archive.open(csv_name) as csv_file:

                reader = pd.read_csv(
                    csv_file,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                )

                for chunk_number, chunk in enumerate(reader, start=1):

                    if total_columns is None:
                        total_columns = list(chunk.columns)

                        missing = required_labels - set(total_columns)

                        if missing:
                            raise ValueError(
                                f"Missing label columns: {missing}"
                            )

                    total_rows += len(chunk)

                    binary = normalize_label(chunk["target-class"])
                    family = normalize_label(chunk[family_col])

                    binary_before.update(binary.value_counts().to_dict())
                    family_before.update(family.value_counts().to_dict())

                    # ------------------------------------------------
                    # 1. EXACT FULL-ROW SIGNATURE
                    # Includes every column, including labels.
                    # ------------------------------------------------

                    full_hash = hash_frame(chunk)

                    exact_frame = pd.DataFrame({
                        "row_hash": full_hash,
                        "binary_label": binary,
                        "family_label": family,
                    })

                    exact_aggregated = (
                        exact_frame
                        .groupby(
                            "row_hash",
                            sort=False,
                            dropna=False
                        )
                        .agg(
                            binary_label=("binary_label", "first"),
                            family_label=("family_label", "first"),
                            occurrences=("row_hash", "size")
                        )
                        .reset_index()
                    )

                    exact_records = [
                        (
                            row.row_hash,
                            row.binary_label,
                            row.family_label,
                            int(row.occurrences)
                        )
                        for row in exact_aggregated.itertuples(index=False)
                    ]

                    upsert_exact_rows(connection, exact_records)

                    # ------------------------------------------------
                    # 2. FEATURE SIGNATURE
                    # Excludes labels only.
                    # All other columns remain in the signature.
                    # ------------------------------------------------

                    feature_columns = [
                        column
                        for column in chunk.columns
                        if column not in required_labels
                    ]

                    feature_hash = hash_frame(
                        chunk[feature_columns]
                    )

                    feature_counts = (
                        pd.DataFrame({"signature": feature_hash})
                        .groupby("signature", sort=False)
                        .size()
                        .reset_index(name="total_rows")
                    )

                    feature_records = [
                        (row.signature, int(row.total_rows))
                        for row in feature_counts.itertuples(index=False)
                    ]

                    upsert_feature_groups(
                        connection,
                        feature_records
                    )

                    # ------------------------------------------------
                    # 3. LABEL COMBINATIONS PER FEATURE SIGNATURE
                    # ------------------------------------------------

                    combo_frame = pd.DataFrame({
                        "signature": feature_hash,
                        "binary_label": binary,
                        "family_label": family,
                    })

                    combos = (
                        combo_frame
                        .groupby(
                            [
                                "signature",
                                "binary_label",
                                "family_label"
                            ],
                            sort=False,
                            dropna=False
                        )
                        .size()
                        .reset_index(name="occurrences")
                    )

                    combo_records = [
                        (
                            row.signature,
                            row.binary_label,
                            row.family_label,
                            int(row.occurrences)
                        )
                        for row in combos.itertuples(index=False)
                    ]

                    upsert_label_combos(
                        connection,
                        combo_records
                    )

                    connection.commit()

                    print(
                        f"Chunk {chunk_number}: "
                        f"{total_rows:,} rows processed"
                    )

        # ========================================================
        # FINAL DATABASE STATISTICS
        # ========================================================

        cursor = connection.cursor()

        unique_full_rows = cursor.execute(
            "SELECT COUNT(*) FROM exact_rows"
        ).fetchone()[0]

        exact_duplicate_rows = total_rows - unique_full_rows

        repeated_feature_groups = cursor.execute("""
            SELECT COUNT(*)
            FROM feature_groups
            WHERE total_rows > 1
        """).fetchone()[0]

        repeated_feature_rows = cursor.execute("""
            SELECT COALESCE(SUM(total_rows - 1), 0)
            FROM feature_groups
            WHERE total_rows > 1
        """).fetchone()[0]

        unique_feature_signatures = cursor.execute(
            "SELECT COUNT(*) FROM feature_groups"
        ).fetchone()[0]

        conflict_stats = cursor.execute("""
            SELECT
                COUNT(
                    CASE WHEN binary_count > 1 THEN 1 END
                ),
                COUNT(
                    CASE
                        WHEN binary_count <= 1
                         AND family_count > 1
                        THEN 1
                    END
                ),
                COUNT(
                    CASE
                        WHEN binary_count > 1
                          OR family_count > 1
                        THEN 1
                    END
                )
            FROM (
                SELECT
                    signature,
                    COUNT(DISTINCT binary_label) AS binary_count,
                    COUNT(DISTINCT family_label) AS family_count
                FROM feature_label_combos
                GROUP BY signature
            )
        """).fetchone()

        binary_conflict_groups = conflict_stats[0]
        family_only_conflict_groups = conflict_stats[1]
        all_conflict_groups = conflict_stats[2]

        # Distribution after keeping one copy of each exact full row.
        unique_distribution = cursor.execute("""
            SELECT
                binary_label,
                family_label,
                COUNT(*)
            FROM exact_rows
            GROUP BY binary_label, family_label
        """).fetchall()

        binary_after = Counter()
        family_after = Counter()

        for binary_label, family_label, count in unique_distribution:
            binary_after[binary_label] += count
            family_after[family_label] += count

        result = {
            "dataset": name,
            "source_zip": zip_name,
            "source_csv": csv_name,
            "rows_before": int(total_rows),
            "columns": len(total_columns),
            "unique_full_rows": int(unique_full_rows),
            "exact_duplicate_rows": int(exact_duplicate_rows),
            "exact_duplicate_percentage": round(
                exact_duplicate_rows / total_rows * 100, 4
            ) if total_rows else 0,
            "rows_after_hypothetical_exact_deduplication": int(
                unique_full_rows
            ),
            "unique_feature_signatures": int(
                unique_feature_signatures
            ),
            "repeated_feature_groups": int(
                repeated_feature_groups
            ),
            "repeated_feature_rows": int(
                repeated_feature_rows
            ),
            "binary_conflict_groups": int(
                binary_conflict_groups
            ),
            "family_only_conflict_groups": int(
                family_only_conflict_groups
            ),
            "all_conflict_groups": int(
                all_conflict_groups
            ),
            "binary_distribution_before": dict(binary_before),
            "binary_distribution_after_exact_dedup": dict(binary_after),
            "family_distribution_before": dict(family_before),
            "family_distribution_after_exact_dedup": dict(family_after),
            "analysis_status": "COMPLETED",
            "data_modified": False,
        }

        print("\nRESULT")
        print("-" * 50)
        print(f"Rows before: {total_rows:,}")
        print(f"Unique full rows: {unique_full_rows:,}")
        print(f"Exact duplicate rows: {exact_duplicate_rows:,}")
        print(f"Exact duplicate rate: {result['exact_duplicate_percentage']}%")
        print(f"Repeated feature groups: {repeated_feature_groups:,}")
        print(f"Repeated feature rows: {repeated_feature_rows:,}")
        print(f"Binary conflict groups: {binary_conflict_groups:,}")
        print(f"Family-only conflict groups: {family_only_conflict_groups:,}")
        print(f"All conflict groups: {all_conflict_groups:,}")

        print("\nBinary distribution before:")
        print(dict(binary_before))

        print("\nBinary distribution after hypothetical exact deduplication:")
        print(dict(binary_after))

        return result

    finally:
        connection.close()


# ============================================================
# RUN ALL DATASETS
# ============================================================

def main():

    print("=" * 70)
    print("DUPLICATE REMOVAL IMPACT ANALYSIS")
    print("=" * 70)

    results = []
    failures = []

    with tempfile.TemporaryDirectory(
        prefix="radar_duplicate_analysis_"
    ) as temp_dir:

        for config in DATASETS:

            try:
                result = analyze_dataset(config, temp_dir)
                results.append(result)

            except Exception as error:
                failures.append({
                    "dataset": config["name"],
                    "error": str(error)
                })

                print("\nERROR:", config["name"])
                print(error)

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    json_path = (
        REPORT_DIR / "duplicate_removal_impact.json"
    )

    csv_path = (
        REPORT_DIR / "duplicate_removal_impact_summary.csv"
    )

    report = {
        "analysis": "Duplicate Removal Impact Analysis",
        "purpose": (
            "Estimate the effect of retaining one copy of each "
            "exact full-row duplicate."
        ),
        "methodology": {
            "exact_duplicate_definition": (
                "Rows with identical signatures across all columns, "
                "including labels."
            ),
            "feature_duplicate_definition": (
                "Rows with identical signatures across all non-label "
                "columns."
            ),
            "conflict_definition": (
                "Repeated feature signatures associated with multiple "
                "binary or family labels."
            ),
            "hash_method": (
                "Pandas 64-bit row hashes. Theoretical hash collisions "
                "are possible, although unlikely."
            ),
            "source_data_modified": False,
            "rows_deleted": False,
        },
        "datasets_analyzed": results,
        "failures": failures,
        "successful_datasets": len(results),
        "failed_datasets": len(failures),
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    if results:
        pd.DataFrame(results).to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig"
        )

    print("\n" + "=" * 70)
    print("DUPLICATE IMPACT ANALYSIS FINISHED")
    print("=" * 70)

    print(f"Successful: {len(results)}")
    print(f"Failed: {len(failures)}")
    print(f"JSON: {json_path}")
    print(f"Summary: {csv_path}")

    if failures:
        print("\nSome datasets failed. Review the errors.")
    else:
        print("\nALL SEVEN DATASETS ANALYZED SUCCESSFULLY.")

    print("\nNO SOURCE OR CLEANED DATASETS WERE MODIFIED.")


if __name__ == "__main__":
    main()

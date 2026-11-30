
from pathlib import Path
import zipfile
import sqlite3
import tempfile
import json

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
)

REPORT_DIR = ROOT / "reports" / "conflicting_label_impact"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000


# ============================================================
# DATASETS
# ============================================================

DATASETS = [
    ("drift-engineered", "dataset-drift.zip",
     "dataset-drift-engineered.csv", "target"),

    ("drift-fasttext", "dataset-drift.zip",
     "dataset-drift-fasttext.csv", "target-class-name"),

    ("drift-all", "dataset-drift.zip",
     "dataset-drift-all.csv", "target-class-name"),

    ("imbalanced-5-engineered", "dataset-imbalanced-5.zip",
     "dataset-imbalanced-5-engineered.csv", "target-class-name"),

    ("imbalanced-5-fasttext", "dataset-imbalanced-5.zip",
     "dataset-imbalanced-5-fasttext.csv", "target-class-name"),

    ("imbalanced-10-engineered", "dataset-imbalanced-10.zip",
     "dataset-imbalanced-10-engineered.csv", "target-class-name"),

    ("imbalanced-10-fasttext", "dataset-imbalanced-10.zip",
     "dataset-imbalanced-10-fasttext.csv", "target-class-name"),
]


# ============================================================
# HELPERS
# ============================================================

def normalize(series):
    return (
        series.astype("string")
        .fillna("<NA>")
        .str.strip()
        .str.lower()
    )


def hash_frame(frame):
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


# ============================================================
# DATASET ANALYSIS
# ============================================================

def analyze_dataset(config, temp_dir):

    name, zip_name, csv_name, family_col = config

    print("\n" + "=" * 70)
    print(f"CONFLICTING LABEL IMPACT: {name}")
    print("=" * 70)

    db_path = Path(temp_dir) / f"{name}.sqlite"

    connection = sqlite3.connect(db_path)
    create_database(connection)

    total_rows = 0
    binary_distribution = {}
    family_distribution = {}

    try:

        zip_path = DATASET_ROOT / zip_name

        with zipfile.ZipFile(zip_path, "r") as archive:

            if csv_name not in archive.namelist():
                raise FileNotFoundError(csv_name)

            with archive.open(csv_name) as csv_file:

                reader = pd.read_csv(
                    csv_file,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                )

                for chunk_number, chunk in enumerate(reader, 1):

                    required = {"target-class", family_col}

                    if not required.issubset(chunk.columns):
                        raise ValueError(
                            f"Missing label columns: {required - set(chunk.columns)}"
                        )

                    binary = normalize(chunk["target-class"])
                    family = normalize(chunk[family_col])

                    binary_distribution = merge_counts(
                        binary_distribution,
                        binary.value_counts().to_dict()
                    )

                    family_distribution = merge_counts(
                        family_distribution,
                        family.value_counts().to_dict()
                    )

                    feature_columns = [
                        col for col in chunk.columns
                        if col not in {"target-class", family_col}
                    ]

                    signature = hash_frame(
                        chunk[feature_columns]
                    )

                    frame = pd.DataFrame({
                        "signature": signature,
                        "binary_label": binary,
                        "family_label": family,
                    })

                    grouped = (
                        frame.groupby(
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

                    records = [
                        (
                            row.signature,
                            row.binary_label,
                            row.family_label,
                            int(row.occurrences)
                        )
                        for row in grouped.itertuples(index=False)
                    ]

                    connection.executemany("""
                        INSERT INTO label_combinations
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(
                            signature,
                            binary_label,
                            family_label
                        )
                        DO UPDATE SET
                            occurrences =
                                occurrences + excluded.occurrences
                    """, records)

                    connection.commit()

                    total_rows += len(chunk)

                    print(
                        f"Chunk {chunk_number}: "
                        f"{total_rows:,} rows processed"
                    )

        # ----------------------------------------------------
        # GROUP-LEVEL CONFLICT ANALYSIS
        # ----------------------------------------------------

        query = """
            SELECT
                COUNT(*) AS total_groups,

                SUM(
                    CASE WHEN binary_count > 1
                    THEN 1 ELSE 0 END
                ) AS binary_conflict_groups,

                SUM(
                    CASE
                        WHEN binary_count = 1
                         AND family_count > 1
                        THEN 1 ELSE 0
                    END
                ) AS family_only_conflict_groups,

                SUM(
                    CASE
                        WHEN binary_count > 1
                          OR family_count > 1
                        THEN 1 ELSE 0
                    END
                ) AS all_conflict_groups,

                SUM(
                    CASE WHEN binary_count > 1
                    THEN total_rows ELSE 0 END
                ) AS rows_in_binary_conflict_groups,

                SUM(
                    CASE
                        WHEN binary_count = 1
                         AND family_count > 1
                        THEN total_rows ELSE 0
                    END
                ) AS rows_in_family_only_conflict_groups,

                SUM(
                    CASE
                        WHEN binary_count > 1
                          OR family_count > 1
                        THEN total_rows ELSE 0
                    END
                ) AS rows_in_all_conflict_groups

            FROM (
                SELECT
                    signature,
                    SUM(occurrences) AS total_rows,
                    COUNT(DISTINCT binary_label) AS binary_count,
                    COUNT(DISTINCT family_label) AS family_count

                FROM label_combinations
                GROUP BY signature
            )
        """

        stats = connection.execute(query).fetchone()

        (
            total_groups,
            binary_conflict_groups,
            family_only_groups,
            all_conflict_groups,
            binary_conflict_rows,
            family_conflict_rows,
            all_conflict_rows
        ) = stats

        unique_rows = connection.execute("""
            SELECT COUNT(*)
            FROM label_combinations
        """).fetchone()[0]

        # ----------------------------------------------------
        # EXPORT EXAMPLES OF CONFLICTING GROUPS
        # ----------------------------------------------------

        examples = connection.execute("""
            SELECT
                lc.signature,
                lc.binary_label,
                lc.family_label,
                lc.occurrences,
                g.total_rows,
                g.binary_count,
                g.family_count

            FROM label_combinations lc

            JOIN (
                SELECT
                    signature,
                    SUM(occurrences) AS total_rows,
                    COUNT(DISTINCT binary_label) AS binary_count,
                    COUNT(DISTINCT family_label) AS family_count
                FROM label_combinations
                GROUP BY signature
                HAVING
                    COUNT(DISTINCT binary_label) > 1
                    OR COUNT(DISTINCT family_label) > 1
            ) g
            ON lc.signature = g.signature

            ORDER BY g.total_rows DESC
            LIMIT 100
        """).fetchall()

        example_records = []

        for row in examples:
            example_records.append({
                "dataset": name,
                "signature": row[0],
                "binary_label": row[1],
                "family_label": row[2],
                "label_combination_rows": row[3],
                "group_total_rows": row[4],
                "binary_label_count": row[5],
                "family_label_count": row[6],
            })

        result = {
            "dataset": name,
            "total_rows": int(total_rows),
            "unique_feature_signatures": int(total_groups),
            "label_combinations": int(unique_rows),

            "binary_conflict_groups": int(
                binary_conflict_groups or 0
            ),

            "family_only_conflict_groups": int(
                family_only_groups or 0
            ),

            "all_conflict_groups": int(
                all_conflict_groups or 0
            ),

            "rows_in_binary_conflict_groups": int(
                binary_conflict_rows or 0
            ),

            "rows_in_family_only_conflict_groups": int(
                family_conflict_rows or 0
            ),

            "rows_in_all_conflict_groups": int(
                all_conflict_rows or 0
            ),

            "percentage_rows_in_conflict_groups": round(
                (all_conflict_rows or 0) / total_rows * 100,
                4
            ) if total_rows else 0,

            "binary_distribution": binary_distribution,
            "family_distribution": family_distribution,

            "conflict_examples": example_records,
            "data_modified": False,
        }

        print("\nRESULT")
        print("-" * 55)

        for key, value in result.items():

            if key != "conflict_examples":
                print(f"{key}: {value}")

        return result

    finally:
        connection.close()


def merge_counts(old, new):

    merged = dict(old)

    for key, value in new.items():
        merged[key] = merged.get(key, 0) + int(value)

    return merged


# ============================================================
# MAIN
# ============================================================

def main():

    results = []
    failures = []
    all_examples = []

    print("=" * 70)
    print("CONFLICTING LABEL IMPACT ANALYSIS")
    print("=" * 70)

    with tempfile.TemporaryDirectory(
        prefix="radar_label_impact_"
    ) as temp_dir:

        for config in DATASETS:

            try:

                result = analyze_dataset(config, temp_dir)

                all_examples.extend(
                    result.pop("conflict_examples")
                )

                results.append(result)

            except Exception as error:

                failures.append({
                    "dataset": config[0],
                    "error": str(error)
                })

                print(f"\nFAILED: {config[0]}")
                print(error)

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    json_path = REPORT_DIR / "conflicting_label_impact.json"
    summary_path = REPORT_DIR / "conflicting_label_impact_summary.csv"
    examples_path = REPORT_DIR / "conflicting_label_examples.csv"

    report = {
        "analysis": "Conflicting Label Impact Analysis",
        "method": {
            "feature_signature": (
                "All non-label columns are included in the signature."
            ),
            "binary_conflict": (
                "One feature signature associated with multiple "
                "binary labels."
            ),
            "family_only_conflict": (
                "One feature signature associated with one binary "
                "label but multiple family labels."
            ),
            "rows_in_conflict_groups": (
                "All rows belonging to a conflicting feature group, "
                "not only the minority-label rows."
            ),
            "hash": "Pandas 64-bit row hashes.",
            "source_modified": False,
            "rows_deleted": False,
        },
        "results": results,
        "failures": failures,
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
            summary_path,
            index=False,
            encoding="utf-8-sig"
        )

    if all_examples:
        pd.DataFrame(all_examples).to_csv(
            examples_path,
            index=False,
            encoding="utf-8-sig"
        )

    print("\n" + "=" * 70)
    print("CONFLICTING LABEL IMPACT ANALYSIS FINISHED")
    print("=" * 70)

    print(f"Successful: {len(results)}")
    print(f"Failed: {len(failures)}")
    print(f"JSON: {json_path}")
    print(f"Summary: {summary_path}")
    print(f"Examples: {examples_path}")

    print("\nNO DATASETS WERE MODIFIED.")


if __name__ == "__main__":
    main()

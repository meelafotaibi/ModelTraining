
from pathlib import Path
import zipfile
import sqlite3
import tempfile
import json
from collections import Counter

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
)

REPORT_DIR = (
    ROOT / "reports" / "paired_representation_investigation"
)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000


# ============================================================
# PAIRED DATASETS
# ============================================================

PAIRS = [
    {
        "name": "drift",
        "zip": "dataset-drift.zip",
        "engineered": "dataset-drift-engineered.csv",
        "fasttext": "dataset-drift-fasttext.csv",
        "engineered_family": "target",
        "fasttext_family": "target-class-name",
    },
    {
        "name": "imbalanced-5",
        "zip": "dataset-imbalanced-5.zip",
        "engineered": "dataset-imbalanced-5-engineered.csv",
        "fasttext": "dataset-imbalanced-5-fasttext.csv",
        "engineered_family": "target-class-name",
        "fasttext_family": "target-class-name",
    },
    {
        "name": "imbalanced-10",
        "zip": "dataset-imbalanced-10.zip",
        "engineered": "dataset-imbalanced-10-engineered.csv",
        "fasttext": "dataset-imbalanced-10-fasttext.csv",
        "engineered_family": "target-class-name",
        "fasttext_family": "target-class-name",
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
        CREATE TABLE mapping (
            engineered_signature TEXT NOT NULL,
            fasttext_signature TEXT NOT NULL,
            binary_label TEXT NOT NULL,
            family_label TEXT NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (
                engineered_signature,
                fasttext_signature,
                binary_label,
                family_label
            )
        )
    """)

    connection.commit()


def insert_mapping(connection, records):

    connection.executemany("""
        INSERT INTO mapping (
            engineered_signature,
            fasttext_signature,
            binary_label,
            family_label,
            occurrences
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(
            engineered_signature,
            fasttext_signature,
            binary_label,
            family_label
        )
        DO UPDATE SET
            occurrences = occurrences + excluded.occurrences
    """, records)

    connection.commit()


# ============================================================
# ANALYSIS
# ============================================================

def analyze_pair(config, temp_dir):

    name = config["name"]
    zip_path = DATASET_ROOT / config["zip"]

    print("\n" + "=" * 70)
    print(f"PAIRED REPRESENTATION ANALYSIS: {name}")
    print("=" * 70)

    db_path = Path(temp_dir) / f"{name}.sqlite"

    connection = sqlite3.connect(db_path)
    create_database(connection)

    total_rows = 0
    chunk_number = 0

    binary_mismatches = 0
    family_mismatches = 0

    engineered_columns = None
    fasttext_columns = None

    binary_distribution = Counter()
    family_distribution = Counter()

    try:

        with zipfile.ZipFile(zip_path, "r") as archive:

            members = archive.namelist()

            for member in [
                config["engineered"],
                config["fasttext"]
            ]:
                if member not in members:
                    raise FileNotFoundError(
                        f"Missing ZIP member: {member}"
                    )

            with archive.open(config["engineered"]) as eng_file, \
                 archive.open(config["fasttext"]) as ft_file:

                eng_reader = pd.read_csv(
                    eng_file,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                )

                ft_reader = pd.read_csv(
                    ft_file,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                )

                eng_family_col = config["engineered_family"]
                ft_family_col = config["fasttext_family"]

                while True:

                    eng_chunk = next(eng_reader, None)
                    ft_chunk = next(ft_reader, None)

                    if eng_chunk is None and ft_chunk is None:
                        break

                    if eng_chunk is None or ft_chunk is None:
                        raise ValueError(
                            "The paired datasets have different "
                            "numbers of chunks or rows."
                        )

                    chunk_number += 1

                    if len(eng_chunk) != len(ft_chunk):
                        raise ValueError(
                            f"Chunk {chunk_number} row counts differ."
                        )

                    if engineered_columns is None:

                        engineered_columns = list(eng_chunk.columns)
                        fasttext_columns = list(ft_chunk.columns)

                        required_eng = {
                            "target-class",
                            eng_family_col
                        }

                        required_ft = {
                            "target-class",
                            ft_family_col
                        }

                        if not required_eng.issubset(
                            engineered_columns
                        ):
                            raise ValueError(
                                "Engineered label columns missing."
                            )

                        if not required_ft.issubset(
                            fasttext_columns
                        ):
                            raise ValueError(
                                "FastText label columns missing."
                            )

                    # ------------------------------------------------
                    # LABEL ALIGNMENT
                    # ------------------------------------------------

                    eng_binary = normalize_label(
                        eng_chunk["target-class"]
                    )

                    ft_binary = normalize_label(
                        ft_chunk["target-class"]
                    )

                    eng_family = normalize_label(
                        eng_chunk[eng_family_col]
                    )

                    ft_family = normalize_label(
                        ft_chunk[ft_family_col]
                    )

                    binary_mismatches += int(
                        (eng_binary != ft_binary).sum()
                    )

                    family_mismatches += int(
                        (eng_family != ft_family).sum()
                    )

                    binary_distribution.update(
                        eng_binary.value_counts().to_dict()
                    )

                    family_distribution.update(
                        eng_family.value_counts().to_dict()
                    )

                    # ------------------------------------------------
                    # FEATURE SIGNATURES
                    # ------------------------------------------------

                    eng_feature_columns = [
                        c for c in eng_chunk.columns
                        if c not in {
                            "target-class",
                            eng_family_col
                        }
                    ]

                    ft_feature_columns = [
                        c for c in ft_chunk.columns
                        if c not in {
                            "target-class",
                            ft_family_col
                        }
                    ]

                    eng_hash = hash_frame(
                        eng_chunk[eng_feature_columns]
                    )

                    ft_hash = hash_frame(
                        ft_chunk[ft_feature_columns]
                    )

                    # ------------------------------------------------
                    # MAP ENGINEERED SIGNATURES TO FASTTEXT SIGNATURES
                    # ------------------------------------------------

                    frame = pd.DataFrame({
                        "engineered_signature": eng_hash,
                        "fasttext_signature": ft_hash,
                        "binary_label": eng_binary,
                        "family_label": eng_family,
                    })

                    grouped = (
                        frame.groupby(
                            [
                                "engineered_signature",
                                "fasttext_signature",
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
                            row.engineered_signature,
                            row.fasttext_signature,
                            row.binary_label,
                            row.family_label,
                            int(row.occurrences)
                        )
                        for row in grouped.itertuples(index=False)
                    ]

                    insert_mapping(connection, records)

                    total_rows += len(eng_chunk)

                    print(
                        f"Chunk {chunk_number}: "
                        f"{total_rows:,} paired rows processed"
                    )

        # ========================================================
        # DATABASE ANALYSIS
        # ========================================================

        cursor = connection.cursor()

        unique_engineered_signatures = cursor.execute("""
            SELECT COUNT(DISTINCT engineered_signature)
            FROM mapping
        """).fetchone()[0]

        unique_fasttext_signatures = cursor.execute("""
            SELECT COUNT(DISTINCT fasttext_signature)
            FROM mapping
        """).fetchone()[0]

        mapping_stats = cursor.execute("""
            SELECT
                COUNT(*),
                COALESCE(SUM(occurrences), 0)
            FROM mapping
        """).fetchone()

        unique_signature_pairs = mapping_stats[0]

        mapping_rows = mapping_stats[1]

        # Number of FastText signatures represented by each
        # engineered signature.
        group_stats = cursor.execute("""
            SELECT
                COUNT(*),
                SUM(
                    CASE WHEN fasttext_count = 1
                    THEN 1 ELSE 0 END
                ),
                SUM(
                    CASE WHEN fasttext_count > 1
                    THEN 1 ELSE 0 END
                ),
                MAX(fasttext_count)
            FROM (
                SELECT
                    engineered_signature,
                    COUNT(DISTINCT fasttext_signature)
                        AS fasttext_count
                FROM mapping
                GROUP BY engineered_signature
            )
        """).fetchone()

        engineered_groups = group_stats[0] or 0
        one_fasttext_group = group_stats[1] or 0
        multiple_fasttext_group = group_stats[2] or 0
        max_fasttext_variants = group_stats[3] or 0

        # Repeated engineered groups only.
        repeated_stats = cursor.execute("""
            SELECT
                COUNT(*),
                SUM(
                    CASE WHEN fasttext_count > 1
                    THEN 1 ELSE 0 END
                )
            FROM (
                SELECT
                    engineered_signature,
                    SUM(occurrences) AS total_rows,
                    COUNT(DISTINCT fasttext_signature)
                        AS fasttext_count
                FROM mapping
                GROUP BY engineered_signature
                HAVING SUM(occurrences) > 1
            )
        """).fetchone()

        repeated_engineered_groups = repeated_stats[0] or 0
        repeated_groups_with_multiple_fasttext = (
            repeated_stats[1] or 0
        )

        result = {
            "dataset_pair": name,
            "rows_compared": int(total_rows),
            "engineered_columns": len(engineered_columns),
            "fasttext_columns": len(fasttext_columns),
            "unique_engineered_signatures": int(
                unique_engineered_signatures
            ),
            "unique_fasttext_signatures": int(
                unique_fasttext_signatures
            ),
            "unique_signature_combinations": int(
                unique_signature_pairs
            ),
            "binary_label_mismatches": int(
                binary_mismatches
            ),
            "family_label_mismatches": int(
                family_mismatches
            ),
            "engineered_signatures_in_mapping": int(
                engineered_groups
            ),
            "engineered_signatures_with_one_fasttext_signature": int(
                one_fasttext_group
            ),
            "engineered_signatures_with_multiple_fasttext_signatures": int(
                multiple_fasttext_group
            ),
            "repeated_engineered_groups": int(
                repeated_engineered_groups
            ),
            "repeated_engineered_groups_with_multiple_fasttext": int(
                repeated_groups_with_multiple_fasttext
            ),
            "maximum_fasttext_variants_per_engineered_signature": int(
                max_fasttext_variants
            ),
            "binary_distribution": dict(binary_distribution),
            "family_distribution": dict(family_distribution),
            "data_modified": False,
        }

        result["label_alignment"] = (
            "MATCHED"
            if binary_mismatches == 0
            and family_mismatches == 0
            else "MISMATCHES_FOUND"
        )

        print("\nRESULT")
        print("-" * 55)

        for key, value in result.items():
            print(f"{key}: {value}")

        return result

    finally:
        connection.close()


# ============================================================
# MAIN
# ============================================================

def main():

    results = []
    failures = []

    print("=" * 70)
    print("PAIRED REPRESENTATION INVESTIGATION")
    print("=" * 70)

    with tempfile.TemporaryDirectory(
        prefix="radar_paired_analysis_"
    ) as temp_dir:

        for config in PAIRS:

            try:
                results.append(
                    analyze_pair(config, temp_dir)
                )

            except Exception as error:

                failures.append({
                    "dataset_pair": config["name"],
                    "error": str(error)
                })

                print(
                    f"\nFAILED: {config['name']}: {error}"
                )

    report = {
        "analysis": "Paired Representation Investigation",
        "purpose": (
            "Investigate whether repeated engineered feature "
            "signatures correspond to different FastText signatures "
            "in paired row order."
        ),
        "method": {
            "pairing": (
                "Sequential row-order pairing between engineered "
                "and FastText representations."
            ),
            "label_alignment_check": True,
            "engineered_signature": (
                "All engineered columns excluding label columns."
            ),
            "fasttext_signature": (
                "All FastText columns excluding label columns."
            ),
            "hash": (
                "Pandas 64-bit row hashes; theoretical collisions "
                "are possible."
            ),
            "source_modified": False,
        },
        "results": results,
        "failures": failures,
        "successful_pairs": len(results),
        "failed_pairs": len(failures),
    }

    json_path = (
        REPORT_DIR / "paired_representation_report.json"
    )

    csv_path = (
        REPORT_DIR / "paired_representation_summary.csv"
    )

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
    print("PAIRED REPRESENTATION ANALYSIS FINISHED")
    print("=" * 70)

    print(f"Successful pairs: {len(results)}")
    print(f"Failed pairs: {len(failures)}")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print("\nNO DATASETS WERE MODIFIED.")


if __name__ == "__main__":
    main()


from pathlib import Path
import zipfile
import sqlite3
import tempfile
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"

REPORT_DIR = ROOT / "reports" / "timestamp_impact_investigation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000

PAIRS = [
    {
        "name": "drift",
        "zip": "dataset-drift.zip",
        "engineered": "dataset-drift-engineered.csv",
        "fasttext": "dataset-drift-fasttext.csv",
        "eng_family": "target",
        "ft_family": "target-class-name",
    },
    {
        "name": "imbalanced-5",
        "zip": "dataset-imbalanced-5.zip",
        "engineered": "dataset-imbalanced-5-engineered.csv",
        "fasttext": "dataset-imbalanced-5-fasttext.csv",
        "eng_family": "target-class-name",
        "ft_family": "target-class-name",
    },
    {
        "name": "imbalanced-10",
        "zip": "dataset-imbalanced-10.zip",
        "engineered": "dataset-imbalanced-10-engineered.csv",
        "fasttext": "dataset-imbalanced-10-fasttext.csv",
        "eng_family": "target-class-name",
        "ft_family": "target-class-name",
    },
]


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
        .map(lambda x: format(int(x), "016x"))
    )


def create_db(connection):
    connection.execute("""
        CREATE TABLE mappings (
            eng_hash TEXT NOT NULL,
            ft_hash_with_timestamp TEXT NOT NULL,
            ft_hash_without_timestamp TEXT NOT NULL,
            binary_label TEXT NOT NULL,
            family_label TEXT NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (
                eng_hash,
                ft_hash_with_timestamp,
                ft_hash_without_timestamp,
                binary_label,
                family_label
            )
        )
    """)
    connection.commit()


def analyze(config, temp_dir):

    name = config["name"]
    zip_path = DATASET_ROOT / config["zip"]

    print("\n" + "=" * 70)
    print(f"TIMESTAMP IMPACT: {name}")
    print("=" * 70)

    db_path = Path(temp_dir) / f"{name}.sqlite"
    connection = sqlite3.connect(db_path)
    create_db(connection)

    total_rows = 0
    binary_mismatches = 0
    family_mismatches = 0

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:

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

                chunk_number = 0

                while True:

                    eng = next(eng_reader, None)
                    ft = next(ft_reader, None)

                    if eng is None and ft is None:
                        break

                    if eng is None or ft is None:
                        raise ValueError("Different row counts.")

                    if len(eng) != len(ft):
                        raise ValueError("Chunk row counts differ.")

                    chunk_number += 1

                    eng_binary = normalize_label(
                        eng["target-class"]
                    )
                    ft_binary = normalize_label(
                        ft["target-class"]
                    )

                    eng_family = normalize_label(
                        eng[config["eng_family"]]
                    )
                    ft_family = normalize_label(
                        ft[config["ft_family"]]
                    )

                    binary_mismatches += int(
                        (eng_binary != ft_binary).sum()
                    )

                    family_mismatches += int(
                        (eng_family != ft_family).sum()
                    )

                    eng_features = [
                        c for c in eng.columns
                        if c not in {
                            "target-class",
                            config["eng_family"]
                        }
                    ]

                    ft_features = [
                        c for c in ft.columns
                        if c not in {
                            "target-class",
                            config["ft_family"]
                        }
                    ]

                    if "@timestamp" not in ft_features:
                        raise ValueError(
                            "FastText timestamp column is missing."
                        )

                    ft_without_timestamp = [
                        c for c in ft_features
                        if c != "@timestamp"
                    ]

                    eng_hash = hash_frame(eng[eng_features])

                    ft_hash_full = hash_frame(ft[ft_features])

                    ft_hash_no_time = hash_frame(
                        ft[ft_without_timestamp]
                    )

                    frame = pd.DataFrame({
                        "eng_hash": eng_hash,
                        "ft_hash_with_timestamp": ft_hash_full,
                        "ft_hash_without_timestamp": ft_hash_no_time,
                        "binary_label": eng_binary,
                        "family_label": eng_family,
                    })

                    grouped = (
                        frame.groupby(
                            [
                                "eng_hash",
                                "ft_hash_with_timestamp",
                                "ft_hash_without_timestamp",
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
                            r.eng_hash,
                            r.ft_hash_with_timestamp,
                            r.ft_hash_without_timestamp,
                            r.binary_label,
                            r.family_label,
                            int(r.occurrences)
                        )
                        for r in grouped.itertuples(index=False)
                    ]

                    connection.executemany("""
                        INSERT INTO mappings VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT DO UPDATE SET
                            occurrences =
                                occurrences + excluded.occurrences
                    """, records)

                    connection.commit()

                    total_rows += len(eng)

                    print(
                        f"Chunk {chunk_number}: "
                        f"{total_rows:,} rows processed"
                    )

        # --------------------------------------------------------
        # COUNT DISTINCT FASTTEXT SIGNATURES PER ENGINEERED GROUP
        # --------------------------------------------------------

        stats = connection.execute("""
            SELECT
                COUNT(*),
                SUM(CASE WHEN full_count = 1 THEN 1 ELSE 0 END),
                SUM(CASE WHEN full_count > 1 THEN 1 ELSE 0 END),
                SUM(CASE WHEN no_time_count = 1 THEN 1 ELSE 0 END),
                SUM(CASE WHEN no_time_count > 1 THEN 1 ELSE 0 END),
                SUM(
                    CASE
                        WHEN full_count > 1 AND no_time_count = 1
                        THEN 1 ELSE 0
                    END
                ),
                MAX(full_count),
                MAX(no_time_count)
            FROM (
                SELECT
                    eng_hash,
                    COUNT(DISTINCT ft_hash_with_timestamp)
                        AS full_count,
                    COUNT(DISTINCT ft_hash_without_timestamp)
                        AS no_time_count
                FROM mappings
                GROUP BY eng_hash
            )
        """).fetchone()

        (
            eng_groups,
            full_one,
            full_multiple,
            no_time_one,
            no_time_multiple,
            timestamp_only_groups,
            max_full,
            max_no_time
        ) = stats

        result = {
            "dataset": name,
            "rows_compared": total_rows,
            "binary_label_mismatches": binary_mismatches,
            "family_label_mismatches": family_mismatches,
            "label_alignment": (
                "MATCHED"
                if binary_mismatches == 0
                and family_mismatches == 0
                else "MISMATCHES_FOUND"
            ),
            "engineered_signature_groups": eng_groups,
            "groups_with_one_fasttext_signature_including_timestamp": full_one,
            "groups_with_multiple_fasttext_signatures_including_timestamp": full_multiple,
            "groups_with_one_fasttext_signature_excluding_timestamp": no_time_one,
            "groups_with_multiple_fasttext_signatures_excluding_timestamp": no_time_multiple,
            "groups_with_timestamp_only_variation": timestamp_only_groups,
            "maximum_fasttext_variants_including_timestamp": max_full,
            "maximum_fasttext_variants_excluding_timestamp": max_no_time,
            "data_modified": False,
        }

        print("\nRESULT")
        print("-" * 55)

        for key, value in result.items():
            print(f"{key}: {value}")

        return result

    finally:
        connection.close()


def main():

    results = []
    failures = []

    with tempfile.TemporaryDirectory(
        prefix="radar_timestamp_analysis_"
    ) as temp_dir:

        for config in PAIRS:
            try:
                results.append(analyze(config, temp_dir))
            except Exception as error:
                failures.append({
                    "dataset": config["name"],
                    "error": str(error)
                })
                print(f"\nFAILED: {config['name']}: {error}")

    report = {
        "analysis": "Timestamp Impact Investigation",
        "purpose": (
            "Measure how excluding @timestamp changes the number "
            "of distinct FastText signatures associated with "
            "each engineered feature signature."
        ),
        "method": {
            "pairing": "Sequential row-order pairing",
            "comparison_1": "FastText signatures including timestamp",
            "comparison_2": "FastText signatures excluding timestamp",
            "hash": "Pandas 64-bit row hashes",
            "source_modified": False,
        },
        "results": results,
        "failures": failures,
    }

    json_path = REPORT_DIR / "timestamp_impact_report.json"
    csv_path = REPORT_DIR / "timestamp_impact_summary.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    if results:
        pd.DataFrame(results).to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig"
        )

    print("\n" + "=" * 70)
    print("TIMESTAMP IMPACT ANALYSIS FINISHED")
    print("=" * 70)
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(failures)}")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print("NO DATASETS WERE MODIFIED.")


if __name__ == "__main__":
    main()

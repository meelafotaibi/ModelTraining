
from pathlib import Path
import zipfile
import sqlite3
import tempfile
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
REPORT_DIR = ROOT / "reports" / "family_label_normalization"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000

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


def normalize(series):
    return (
        series.astype("string")
        .fillna("<NA>")
        .str.strip()
        .str.lower()
    )


def family_name(series):
    # Remove sample/hash suffix after the first hyphen.
    # Example: medusa-abc123 -> medusa
    return series.str.split("-", n=1).str[0]


def hash_frame(frame):
    return (
        pd.util.hash_pandas_object(
            frame, index=False, categorize=True
        )
        .astype("uint64")
        .map(lambda x: format(int(x), "016x"))
    )


def analyze(config, temp_dir):

    name, zip_name, csv_name, family_col = config

    print("\n" + "=" * 65)
    print("FAMILY LABEL NORMALIZATION:", name)
    print("=" * 65)

    db = sqlite3.connect(
        Path(temp_dir) / f"{name}.sqlite"
    )

    db.execute("""
        CREATE TABLE labels (
            signature TEXT,
            binary_label TEXT,
            family_name TEXT,
            full_family_label TEXT,
            occurrences INTEGER,
            PRIMARY KEY (
                signature,
                binary_label,
                family_name,
                full_family_label
            )
        )
    """)

    total_rows = 0

    try:
        with zipfile.ZipFile(DATASET_ROOT / zip_name) as archive:
            with archive.open(csv_name) as source:

                reader = pd.read_csv(
                    source,
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                )

                for chunk_no, chunk in enumerate(reader, 1):

                    binary = normalize(chunk["target-class"])
                    full_family = normalize(chunk[family_col])
                    normalized_family = family_name(full_family)

                    features = [
                        col for col in chunk.columns
                        if col not in {"target-class", family_col}
                    ]

                    signatures = hash_frame(chunk[features])

                    frame = pd.DataFrame({
                        "signature": signatures,
                        "binary_label": binary,
                        "family_name": normalized_family,
                        "full_family_label": full_family,
                    })

                    grouped = (
                        frame.groupby(
                            [
                                "signature",
                                "binary_label",
                                "family_name",
                                "full_family_label"
                            ],
                            sort=False,
                            dropna=False
                        )
                        .size()
                        .reset_index(name="occurrences")
                    )

                    records = [
                        (
                            r.signature,
                            r.binary_label,
                            r.family_name,
                            r.full_family_label,
                            int(r.occurrences)
                        )
                        for r in grouped.itertuples(index=False)
                    ]

                    db.executemany("""
                        INSERT INTO labels VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(
                            signature,
                            binary_label,
                            family_name,
                            full_family_label
                        )
                        DO UPDATE SET
                            occurrences =
                            occurrences + excluded.occurrences
                    """, records)

                    db.commit()
                    total_rows += len(chunk)

                    print(
                        f"Chunk {chunk_no}: {total_rows:,} rows processed"
                    )

        query = """
        SELECT
            COUNT(*) AS groups_count,

            SUM(CASE WHEN binary_count > 1
                THEN 1 ELSE 0 END) AS binary_conflict_groups,

            SUM(CASE WHEN binary_count = 1
                      AND family_count > 1
                THEN 1 ELSE 0 END) AS actual_family_conflict_groups,

            SUM(CASE WHEN binary_count = 1
                      AND family_count = 1
                      AND full_family_count > 1
                THEN 1 ELSE 0 END) AS same_family_different_ids,

            SUM(CASE WHEN binary_count > 1
                THEN total_rows ELSE 0 END) AS binary_conflict_rows,

            SUM(CASE WHEN binary_count = 1
                      AND family_count > 1
                THEN total_rows ELSE 0 END) AS actual_family_conflict_rows,

            SUM(CASE WHEN binary_count = 1
                      AND family_count = 1
                      AND full_family_count > 1
                THEN total_rows ELSE 0 END) AS same_family_different_id_rows

        FROM (
            SELECT
                signature,
                SUM(occurrences) AS total_rows,
                COUNT(DISTINCT binary_label) AS binary_count,
                COUNT(DISTINCT family_name) AS family_count,
                COUNT(DISTINCT full_family_label) AS full_family_count
            FROM labels
            GROUP BY signature
        )
        """

        row = db.execute(query).fetchone()

        keys = [
            "unique_feature_signatures",
            "binary_conflict_groups",
            "actual_family_conflict_groups",
            "same_family_different_ids_groups",
            "binary_conflict_rows",
            "actual_family_conflict_rows",
            "same_family_different_ids_rows",
        ]

        result = {
            "dataset": name,
            "total_rows": total_rows,
            **{
                key: int(value or 0)
                for key, value in zip(keys, row)
            }
        }

        result["binary_conflict_percentage"] = round(
            result["binary_conflict_rows"] / total_rows * 100, 4
        )

        result["actual_family_conflict_percentage"] = round(
            result["actual_family_conflict_rows"] / total_rows * 100, 4
        )

        result["same_family_different_ids_percentage"] = round(
            result["same_family_different_ids_rows"] / total_rows * 100, 4
        )

        result["data_modified"] = False

        print("\nRESULT")
        for key, value in result.items():
            print(f"{key}: {value}")

        return result

    finally:
        db.close()


def main():

    results = []
    failures = []

    with tempfile.TemporaryDirectory(
        prefix="radar_family_normalization_"
    ) as temp_dir:

        for config in DATASETS:
            try:
                results.append(analyze(config, temp_dir))
            except Exception as error:
                failures.append({
                    "dataset": config[0],
                    "error": str(error)
                })
                print("FAILED:", config[0], error)

    report = {
        "analysis": "Family Label Normalization",
        "method": (
            "Family name is extracted as the text before the first hyphen. "
            "Binary labels are analyzed separately."
        ),
        "results": results,
        "failures": failures,
        "source_data_modified": False,
    }

    json_path = REPORT_DIR / "family_label_normalization.json"
    csv_path = REPORT_DIR / "family_label_normalization_summary.csv"

    json_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    if results:
        pd.DataFrame(results).to_csv(
            csv_path, index=False, encoding="utf-8-sig"
        )

    print("\n" + "=" * 65)
    print("FAMILY LABEL NORMALIZATION FINISHED")
    print("Successful:", len(results))
    print("Failed:", len(failures))
    print("JSON:", json_path)
    print("CSV:", csv_path)
    print("NO DATASETS WERE MODIFIED.")


if __name__ == "__main__":
    main()

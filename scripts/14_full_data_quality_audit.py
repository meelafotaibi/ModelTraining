
from pathlib import Path
import zipfile
import json
import hashlib
import sqlite3
import csv
import pandas as pd
import numpy as np

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
)

REPORT_DIR = ROOT / "reports" / "data_quality_audit"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 25_000

FILES_TO_AUDIT = [
    ("dataset-drift.zip", "dataset-drift-engineered.csv"),
    ("dataset-drift.zip", "dataset-drift-fasttext.csv"),
    ("dataset-drift.zip", "dataset-drift-all.csv"),
    ("dataset-imbalanced-5.zip", "dataset-imbalanced-5-engineered.csv"),
    ("dataset-imbalanced-5.zip", "dataset-imbalanced-5-fasttext.csv"),
    ("dataset-imbalanced-10.zip", "dataset-imbalanced-10-engineered.csv"),
    ("dataset-imbalanced-10.zip", "dataset-imbalanced-10-fasttext.csv"),
]

LABEL_COLUMNS = {
    "target-class",
    "target-class-name",
    "target",
}

TIMESTAMP_FORMATS = [
    "%b %d, %Y @ %H:%M:%S.%f",
    "%M:%S.%f",
]


# ============================================================
# HELPERS
# ============================================================

def safe_value(value):
    if pd.isna(value):
        return None

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    return str(value)


def hash_row(row):
    payload = json.dumps(
        [safe_value(value) for value in row],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_timestamp(series):
    text = series.astype("string").str.strip()

    parsed = pd.Series(
        pd.NaT,
        index=series.index,
        dtype="datetime64[ns]",
    )

    for fmt in TIMESTAMP_FORMATS:
        remaining = parsed.isna() & text.notna()

        if remaining.any():
            parsed.loc[remaining] = pd.to_datetime(
                text.loc[remaining],
                format=fmt,
                errors="coerce",
            )

    return parsed


# ============================================================
# FILE AUDIT
# ============================================================

def audit_file(archive_name, csv_name):

    archive_path = DATASET_ROOT / archive_name

    if not archive_path.exists():
        raise FileNotFoundError(archive_path)

    print("\n" + "=" * 75)
    print("AUDITING:", csv_name)
    print("=" * 75)

    result = {
        "file": csv_name,
        "source_archive": archive_name,
        "total_rows": 0,
        "total_columns": 0,
        "columns": [],
        "column_profiles": {},
        "target_distributions": {},
        "timestamp_validation": {},
        "duplicate_analysis": {},
        "findings": [],
    }

    column_stats = {}
    target_counts = {}

    full_row_hashes = set()
    feature_hash_labels = {}

    total_exact_duplicates = 0
    total_feature_duplicates = 0
    conflicting_label_rows = 0

    with sqlite3.connect(":memory:") as db:

        db.execute("""
            CREATE TABLE distinct_values (
                column_name TEXT,
                value TEXT,
                PRIMARY KEY (column_name, value)
            )
        """)

        with zipfile.ZipFile(archive_path, "r") as archive:

            if csv_name not in archive.namelist():
                raise FileNotFoundError(
                    f"{csv_name} not found in {archive_name}"
                )

            with archive.open(csv_name) as source:

                reader = pd.read_csv(
                    source,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                    encoding="utf-8",
                )

                for chunk_number, chunk in enumerate(reader, start=1):

                    rows = len(chunk)
                    result["total_rows"] += rows

                    if not result["columns"]:
                        result["columns"] = list(chunk.columns)
                        result["total_columns"] = len(chunk.columns)

                    labels = [
                        col for col in chunk.columns
                        if col in LABEL_COLUMNS
                    ]

                    feature_columns = [
                        col for col in chunk.columns
                        if col not in LABEL_COLUMNS
                    ]

                    # ------------------------------------------------
                    # COLUMN QUALITY
                    # ------------------------------------------------

                    for col in chunk.columns:

                        series = chunk[col]

                        if col not in column_stats:
                            column_stats[col] = {
                                "dtypes_seen": set(),
                                "null_count": 0,
                                "whitespace_only_count": 0,
                                "non_finite_count": 0,
                                "numeric_conversion_failures": 0,
                                "numeric_non_null_count": 0,
                                "text_non_null_count": 0,
                                "sample_values": [],
                            }

                        stats = column_stats[col]

                        stats["dtypes_seen"].add(str(series.dtype))

                        null_count = int(series.isna().sum())
                        stats["null_count"] += null_count

                        text = series.astype("string")

                        whitespace = (
                            text.notna() & text.str.strip().eq("")
                        )

                        stats["whitespace_only_count"] += int(
                            whitespace.sum()
                        )

                        numeric = pd.to_numeric(
                            series,
                            errors="coerce",
                        )

                        numeric_count = int(numeric.notna().sum())

                        stats["numeric_non_null_count"] += numeric_count

                        stats["text_non_null_count"] += (
                            int(series.notna().sum()) - numeric_count
                        )

                        stats["numeric_conversion_failures"] += int(
                            (series.notna() & numeric.isna()).sum()
                        )

                        if pd.api.types.is_numeric_dtype(numeric):
                            stats["non_finite_count"] += int(
                                (
                                    numeric.notna()
                                    & ~np.isfinite(numeric)
                                ).sum()
                            )

                        # Exact distinct values stored on SQLite.
                        values = set()

                        for value in series.dropna().tolist():
                            values.add(str(safe_value(value)))

                        db.executemany(
                            """
                            INSERT OR IGNORE INTO distinct_values
                            VALUES (?, ?)
                            """,
                            [(col, value) for value in values],
                        )

                        for value in series.dropna().head(5):
                            safe = safe_value(value)

                            if safe not in stats["sample_values"]:
                                stats["sample_values"].append(safe)

                    # ------------------------------------------------
                    # LABEL DISTRIBUTIONS
                    # ------------------------------------------------

                    for label_col in labels:

                        counts = chunk[label_col].value_counts(
                            dropna=False
                        )

                        label_counts = target_counts.setdefault(
                            label_col, {}
                        )

                        for label, count in counts.items():
                            key = str(safe_value(label))

                            label_counts[key] = (
                                label_counts.get(key, 0) + int(count)
                            )

                    # ------------------------------------------------
                    # DUPLICATE ANALYSIS
                    # ------------------------------------------------

                    feature_indices = [
                        chunk.columns.get_loc(col)
                        for col in feature_columns
                    ]

                    label_indices = [
                        chunk.columns.get_loc(col)
                        for col in labels
                    ]

                    values = chunk.to_numpy(dtype=object)

                    for row in values:

                        row_hash = hash_row(row)

                        if row_hash in full_row_hashes:
                            total_exact_duplicates += 1
                        else:
                            full_row_hashes.add(row_hash)

                        feature_row = [
                            row[index] for index in feature_indices
                        ]

                        feature_hash = hash_row(feature_row)

                        if feature_hash in feature_hash_labels:
                            total_feature_duplicates += 1

                            previous_labels = (
                                feature_hash_labels[feature_hash]
                            )

                            current_labels = tuple(
                                safe_value(row[index])
                                for index in label_indices
                            )

                            if previous_labels != current_labels:
                                conflicting_label_rows += 1
                        else:
                            feature_hash_labels[feature_hash] = tuple(
                                safe_value(row[index])
                                for index in label_indices
                            )

                    # ------------------------------------------------
                    # TIMESTAMP ANALYSIS
                    # ------------------------------------------------

                    if "@timestamp" in chunk.columns:

                        timestamps = chunk["@timestamp"]
                        parsed = parse_timestamp(timestamps)

                        ts = result["timestamp_validation"]

                        ts["non_null_count"] = (
                            ts.get("non_null_count", 0)
                            + int(timestamps.notna().sum())
                        )

                        ts["invalid_count"] = (
                            ts.get("invalid_count", 0)
                            + int(
                                (
                                    timestamps.notna()
                                    & parsed.isna()
                                ).sum()
                            )
                        )

                        valid = parsed.dropna()

                        if not valid.empty:
                            current_min = valid.min().isoformat()
                            current_max = valid.max().isoformat()

                            previous_min = ts.get("minimum")
                            previous_max = ts.get("maximum")

                            if (
                                previous_min is None
                                or current_min < previous_min
                            ):
                                ts["minimum"] = current_min

                            if (
                                previous_max is None
                                or current_max > previous_max
                            ):
                                ts["maximum"] = current_max

                    print(
                        f"Chunk {chunk_number} | "
                        f"Rows processed: {result['total_rows']:,}"
                    )

        # ========================================================
        # FINALIZE COLUMN STATISTICS
        # ========================================================

        for col, stats in column_stats.items():

            distinct_count = db.execute(
                """
                SELECT COUNT(*)
                FROM distinct_values
                WHERE column_name = ?
                """,
                (col,),
            ).fetchone()[0]

            profile = {
                "dtypes_seen": sorted(stats["dtypes_seen"]),
                "null_count": stats["null_count"],
                "whitespace_only_count": (
                    stats["whitespace_only_count"]
                ),
                "numeric_conversion_failures": (
                    stats["numeric_conversion_failures"]
                ),
                "numeric_non_null_count": (
                    stats["numeric_non_null_count"]
                ),
                "text_non_null_count": (
                    stats["text_non_null_count"]
                ),
                "non_finite_count": stats["non_finite_count"],
                "distinct_non_null_values": distinct_count,
                "is_constant": distinct_count <= 1,
                "sample_values": stats["sample_values"],
            }

            result["column_profiles"][col] = profile

            if profile["is_constant"]:
                result["findings"].append({
                    "type": "constant_column",
                    "column": col,
                    "distinct_values": distinct_count,
                })

            if profile["null_count"] > 0:
                result["findings"].append({
                    "type": "missing_values",
                    "column": col,
                    "count": profile["null_count"],
                })

            if profile["whitespace_only_count"] > 0:
                result["findings"].append({
                    "type": "whitespace_only_values",
                    "column": col,
                    "count": profile["whitespace_only_count"],
                })

            if profile["non_finite_count"] > 0:
                result["findings"].append({
                    "type": "non_finite_values",
                    "column": col,
                    "count": profile["non_finite_count"],
                })

            if profile["numeric_conversion_failures"] > 0:
                result["findings"].append({
                    "type": "numeric_conversion_failures",
                    "column": col,
                    "count": profile["numeric_conversion_failures"],
                })

    result["target_distributions"] = target_counts

    result["duplicate_analysis"] = {
        "exact_duplicate_rows": total_exact_duplicates,
        "feature_duplicate_rows": total_feature_duplicates,
        "conflicting_label_rows": conflicting_label_rows,
    }

    if result["timestamp_validation"]:
        ts = result["timestamp_validation"]

        ts["valid_count"] = (
            ts["non_null_count"] - ts["invalid_count"]
        )

    print("\nAUDIT SUMMARY")
    print("Rows:", f"{result['total_rows']:,}")
    print("Columns:", result["total_columns"])
    print("Exact duplicate rows:", f"{total_exact_duplicates:,}")
    print("Feature duplicate rows:", f"{total_feature_duplicates:,}")
    print("Conflicting label rows:", f"{conflicting_label_rows:,}")

    return result


# ============================================================
# REPORT GENERATION
# ============================================================

def main():

    all_results = []

    for archive_name, csv_name in FILES_TO_AUDIT:

        result = audit_file(archive_name, csv_name)
        all_results.append(result)

    # JSON report
    json_path = REPORT_DIR / "data_quality_audit.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # CSV summary
    summary_path = REPORT_DIR / "data_quality_summary.csv"

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "dataset",
            "rows",
            "columns",
            "exact_duplicate_rows",
            "feature_duplicate_rows",
            "conflicting_label_rows",
            "total_null_values",
            "total_whitespace_values",
            "total_non_finite_values",
            "constant_columns",
        ])

        for result in all_results:

            profiles = result["column_profiles"]

            writer.writerow([
                result["file"],
                result["total_rows"],
                result["total_columns"],
                result["duplicate_analysis"]["exact_duplicate_rows"],
                result["duplicate_analysis"]["feature_duplicate_rows"],
                result["duplicate_analysis"]["conflicting_label_rows"],
                sum(p["null_count"] for p in profiles.values()),
                sum(
                    p["whitespace_only_count"]
                    for p in profiles.values()
                ),
                sum(
                    p["non_finite_count"]
                    for p in profiles.values()
                ),
                sum(
                    p["is_constant"]
                    for p in profiles.values()
                ),
            ])

    # Markdown findings
    findings_path = REPORT_DIR / "data_quality_findings.md"

    with open(findings_path, "w", encoding="utf-8") as file:

        file.write("# RADAR Data Quality Audit\n\n")
        file.write("## Dataset summaries\n\n")

        for result in all_results:

            file.write(f"### {result['file']}\n\n")
            file.write(
                f"- Rows: {result['total_rows']:,}\n"
            )
            file.write(
                f"- Columns: {result['total_columns']}\n"
            )
            file.write(
                f"- Exact duplicate rows: "
                f"{result['duplicate_analysis']['exact_duplicate_rows']:,}\n"
            )
            file.write(
                f"- Feature duplicate rows: "
                f"{result['duplicate_analysis']['feature_duplicate_rows']:,}\n"
            )
            file.write(
                f"- Conflicting label rows: "
                f"{result['duplicate_analysis']['conflicting_label_rows']:,}\n"
            )

            file.write("\n#### Target distributions\n\n")

            for col, counts in result["target_distributions"].items():
                file.write(f"**{col}**\n\n")

                for label, count in counts.items():
                    file.write(f"- {label}: {count:,}\n")

                file.write("\n")

            file.write("#### Findings\n\n")

            if result["findings"]:
                for finding in result["findings"]:
                    file.write(
                        f"- {finding['type']}: "
                        f"{finding.get('column', '')} "
                        f"({finding.get('count', finding.get('distinct_values', ''))})\n"
                    )
            else:
                file.write("- No column-level findings.\n")

            file.write("\n---\n\n")

    print("\n" + "=" * 75)
    print("FULL DATA QUALITY AUDIT COMPLETED")
    print("=" * 75)
    print("JSON:", json_path)
    print("CSV:", summary_path)
    print("Markdown:", findings_path)


if __name__ == "__main__":
    main()

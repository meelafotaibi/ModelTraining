from datetime import datetime
import io
import json
import logging
from pathlib import Path
import zipfile
import pandas as pd


def setup_logger(log_dir: Path) -> logging.Logger:
    """Configure console and file logging for Phase 2."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"02_structural_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger("phase2_structural_audit")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def infer_column_role_hypothesis(col_name: str, series: pd.Series) -> str:
    """Assign a tentative role hypothesis only until verified against docs and data evidence."""
    low = col_name.lower().strip()

    if any(k in low for k in ["target", "label", "class", "malicious", "ransom"]):
        return "hypothesis: label_or_target"
    if any(k in low for k in ["time", "timestamp", "date", "utc", "@timestamp"]):
        return "hypothesis: timestamp"
    if low in {"id", "pid", "ppid", "guid", "processid", "parentprocessid"} or low.endswith("_id") or low.endswith("id"):
        return "hypothesis: identifier"

    if len(series) > 0 and series.dtype == "object":
        nunique = series.nunique(dropna=True)
        if nunique > 0.8 * len(series) and nunique > 50:
            return "hypothesis: high_cardinality_text_or_id"

    return "hypothesis: feature_or_attribute"


def audit_csv_from_zip(zip_path: Path, inner_csv_name: str, logger: logging.Logger) -> list[dict]:
    """Read a CSV member from a ZIP archive in memory and produce per-column structural audit rows."""
    logger.info(f"Auditing inner CSV '{inner_csv_name}' inside '{zip_path.name}'...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_bytes = zf.read(inner_csv_name)

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    except UnicodeDecodeError:
        logger.warning(f"UTF-8 decode failed for '{inner_csv_name}', falling back to 'latin-1'...")
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1", low_memory=False)

    total_rows, total_cols = df.shape
    total_mem_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
    logger.info(
        f"Loaded '{inner_csv_name}' -> Rows: {total_rows:,} | Columns: {total_cols} | Memory: {total_mem_mb} MB"
    )

    label_candidates = [c for c in df.columns if any(k in c.lower() for k in ["target", "label", "class"])]
    for lc in label_candidates:
        vc = df[lc].value_counts(dropna=False).to_dict()
        logger.info(f"  Candidate label distribution for '{lc}': {vc}")

    records = []
    for idx, col in enumerate(df.columns):
        s = df[col]
        null_cnt = int(s.isna().sum())
        non_null_cnt = int(total_rows - null_cnt)
        null_pct = round((null_cnt / total_rows) * 100, 4) if total_rows > 0 else 0.0
        nunique_non_null = int(s.nunique(dropna=True))
        is_constant = nunique_non_null <= 1
        col_mem_kb = round(s.memory_usage(deep=True) / 1024, 2)

        sample_vals = s.dropna().unique()[:3].tolist()
        sample_str = " | ".join(str(v)[:60] for v in sample_vals)

        records.append(
            {
                "archive_name": zip_path.name,
                "inner_file": inner_csv_name,
                "column_index": idx,
                "column_name": col,
                "dtype": str(s.dtype),
                "role_hypothesis": infer_column_role_hypothesis(col, s),
                "total_rows": total_rows,
                "total_columns": total_cols,
                "non_null_count": non_null_cnt,
                "missing_count": null_cnt,
                "missing_pct": null_pct,
                "unique_non_null": nunique_non_null,
                "is_constant": is_constant,
                "column_memory_kb": col_mem_kb,
                "dataset_memory_mb": total_mem_mb,
                "sample_values": sample_str,
            }
        )

    return records


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent if script_dir.name == "scripts" else Path.cwd()

    radar_root = project_root / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
    reports_dir = project_root / "reports"
    logs_dir = project_root / "logs"

    logger = setup_logger(logs_dir)
    logger.info("=== Phase 2: Structural Audit & Dataset Comparison Started ===")

    candidate_zips = [
        radar_root / "dataset-imbalanced-5.zip",
        radar_root / "dataset-imbalanced-10.zip",
    ]

    all_records = []
    comparison_summary = []

    for zp in candidate_zips:
        if not zp.exists():
            logger.error(f"Candidate archive not found: {zp}")
            continue

        with zipfile.ZipFile(zp, "r") as zf:
            csv_members = [
                m.filename for m in zf.infolist() if not m.is_dir() and m.filename.lower().endswith(".csv")
            ]

        logger.info(f"Archive '{zp.name}' contains CSV members: {csv_members}")

        for csv_name in sorted(csv_members):
            try:
                file_records = audit_csv_from_zip(zp, csv_name, logger)
                all_records.extend(file_records)

                if file_records:
                    r0 = file_records[0]
                    const_cols = sum(1 for x in file_records if x["is_constant"])
                    cols_with_nulls = sum(1 for x in file_records if x["missing_count"] > 0)
                    col_names = [x["column_name"] for x in file_records]

                    comparison_summary.append(
                        {
                            "archive": zp.name,
                            "inner_file": csv_name,
                            "rows": r0["total_rows"],
                            "columns": r0["total_columns"],
                            "memory_mb": r0["dataset_memory_mb"],
                            "columns_with_missing": cols_with_nulls,
                            "constant_columns": const_cols,
                            "column_names": col_names,
                        }
                    )
            except Exception as exc:
                logger.exception(f"Failed auditing '{csv_name}' in '{zp.name}': {exc}")

    if not all_records:
        logger.error("No structural audit records were produced.")
        return

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_csv = reports_dir / "02_structural_audit.csv"
    df_audit = pd.DataFrame(all_records)
    df_audit.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info(f"Saved structural audit report to: {out_csv}")

    by_group: dict[str, list[dict]] = {}
    for item in comparison_summary:
        fname = item["inner_file"].lower()
        group = "other"
        for tag in ["engineered", "fasttext", "all"]:
            if tag in fname:
                group = tag
                break
        by_group.setdefault(group, []).append(item)

    print("\n=== Comparison Summary: dataset-imbalanced-5 vs dataset-imbalanced-10 ===")
    for group, items in by_group.items():
        print(f"\n--- Variant Group: {group} ---")
        for it in items:
            print(
                f"  * {it['archive']} -> {it['inner_file']} | Rows: {it['rows']:,} | "
                f"Cols: {it['columns']} | Mem: {it['memory_mb']} MB | "
                f"Cols w/ Nulls: {it['columns_with_missing']} | Const Cols: {it['constant_columns']}"
            )
        if len(items) == 2:
            set_a = set(items[0]["column_names"])
            set_b = set(items[1]["column_names"])
            exact_same_order = items[0]["column_names"] == items[1]["column_names"]
            print(f"  * Identical column set: {set_a == set_b} | Exact same order: {exact_same_order}")
            if set_a != set_b:
                print(f"    - Only in first: {sorted(set_a - set_b)}")
                print(f"    - Only in second: {sorted(set_b - set_a)}")

    summary_json = reports_dir / "02_imbalanced_comparison_summary.json"
    summary_json.write_text(json.dumps(comparison_summary, indent=2), encoding="utf-8")
    logger.info(f"Saved comparison summary to: {summary_json}")


if __name__ == "__main__":
    main()
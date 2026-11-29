import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# Target columns that must always be excluded from model features
TARGET_COLUMNS = ["target-class", "target-class-name"]


def load_engineered_from_zip(zip_path: Path, inner_csv_name: str) -> pd.DataFrame:
    """Load an engineered CSV file from inside a ZIP archive."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        if inner_csv_name not in zf.namelist():
            raise KeyError(
                f"Inner file '{inner_csv_name}' not found in '{zip_path}'. "
                f"Available files: {zf.namelist()}"
            )
        with zf.open(inner_csv_name) as csv_file:
            return pd.read_csv(csv_file)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return engineered feature columns and verify target/class columns are excluded."""
    feature_cols = [c for c in df.columns if c not in TARGET_COLUMNS]
    leaked = [c for c in feature_cols if "target" in c.lower() or "class" in c.lower()]
    if leaked:
        raise ValueError(f"Potential target/class columns found in features: {leaked}")
    return feature_cols


def audit_single_dataset(df: pd.DataFrame, feature_cols: list[str], label: str) -> pd.DataFrame:
    """Compute feature quality metrics for each engineered feature in one dataset."""
    n_rows = len(df)
    records = []

    for col in feature_cols:
        s = df[col]
        is_numeric = pd.api.types.is_numeric_dtype(s)

        unique_count = int(s.nunique(dropna=True))
        zero_count = int((s == 0).sum()) if is_numeric else 0
        zero_pct = float((zero_count / n_rows) * 100.0) if n_rows > 0 else 0.0

        if is_numeric:
            s_float = pd.to_numeric(s, errors="coerce")
            finite_mask = np.isfinite(s_float)
            inf_count = int(np.isinf(s_float).sum())
            neg_count = int((s_float < 0).sum())
            neg_pct = float((neg_count / n_rows) * 100.0) if n_rows > 0 else 0.0

            finite_vals = s_float[finite_mask]
            mean_val = float(finite_vals.mean()) if len(finite_vals) > 0 else np.nan
            std_val = float(finite_vals.std(ddof=1)) if len(finite_vals) > 1 else np.nan
            min_val = float(finite_vals.min()) if len(finite_vals) > 0 else np.nan
            max_val = float(finite_vals.max()) if len(finite_vals) > 0 else np.nan
        else:
            inf_count = 0
            neg_count = 0
            neg_pct = 0.0
            mean_val = np.nan
            std_val = np.nan
            min_val = np.nan
            max_val = np.nan

        records.append(
            {
                "dataset": label,
                "feature": col,
                "dtype": str(s.dtype),
                "unique_count": unique_count,
                "zero_count": zero_count,
                "zero_pct": round(zero_pct, 4),
                "mean": mean_val,
                "std": std_val,
                "min": min_val,
                "max": max_val,
                "negative_count": neg_count,
                "negative_pct": round(neg_pct, 4),
                "inf_count": inf_count,
            }
        )

    return pd.DataFrame(records)


def row_duplication_summary(df: pd.DataFrame, feature_cols: list[str], label: str) -> dict:
    """Summarize row-level duplicates (full rows, feature-only rows, and label conflicts)."""
    total_rows = int(len(df))
    dup_all_cols = int(df.duplicated(keep="first").sum())
    dup_features_only = int(df.duplicated(subset=feature_cols, keep="first").sum())

    # Rows sharing identical feature values but conflicting binary target labels
    conflict_rows = 0
    if "target-class" in df.columns:
        grouped_targets = df.groupby(feature_cols, dropna=False)["target-class"].nunique()
        conflict_features = grouped_targets[grouped_targets > 1].index
        if len(conflict_features) > 0:
            conflict_rows = int(
                df.set_index(feature_cols).index.isin(conflict_features).sum()
            )

    return {
        "dataset": label,
        "total_rows": total_rows,
        "duplicate_full_rows": dup_all_cols,
        "duplicate_full_rows_pct": round((dup_all_cols / total_rows) * 100.0, 4) if total_rows else 0.0,
        "duplicate_feature_rows": dup_features_only,
        "duplicate_feature_rows_pct": round((dup_features_only / total_rows) * 100.0, 4) if total_rows else 0.0,
        "conflicting_label_rows_same_features": conflict_rows,
    }


def build_comparison_table(audit_5: pd.DataFrame, audit_10: pd.DataFrame) -> pd.DataFrame:
    """Merge and compare per-feature distributions between the 5% and 10% datasets."""
    merged = pd.merge(
        audit_5,
        audit_10,
        on=["feature", "dtype"],
        suffixes=("_5pct", "_10pct"),
        how="outer",
    )

    merged["unique_diff_10_minus_5"] = merged["unique_count_10pct"] - merged["unique_count_5pct"]
    merged["zero_pct_diff_10_minus_5"] = (merged["zero_pct_10pct"] - merged["zero_pct_5pct"]).round(4)
    merged["mean_diff_10_minus_5"] = merged["mean_10pct"] - merged["mean_5pct"]
    merged["std_diff_10_minus_5"] = merged["std_10pct"] - merged["std_5pct"]
    merged["neg_pct_diff_10_minus_5"] = (merged["negative_pct_10pct"] - merged["negative_pct_5pct"]).round(4)
    merged["inf_diff_10_minus_5"] = merged["inf_count_10pct"] - merged["inf_count_5pct"]

    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Feature Quality Audit for Engineered Features")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(r"data\extracted\JamilIsp-RADAR-cb0c4c2"),
        help="Base directory containing the ZIP archives",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"reports\feature_quality_audit"),
        help="Output directory for audit reports",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    zip_5 = args.base_dir / "dataset-imbalanced-5.zip"
    zip_10 = args.base_dir / "dataset-imbalanced-10.zip"
 
    df_5 = load_engineered_from_zip(zip_5, "dataset-imbalanced-5-engineered.csv")
    df_10 = load_engineered_from_zip(zip_10, "dataset-imbalanced-10-engineered.csv")

    cols_5 = get_feature_columns(df_5)
    cols_10 = get_feature_columns(df_10)

    if cols_5 != cols_10:
        raise ValueError("Feature column list mismatch between 5% and 10% datasets.")

    # Explicit assertion that target columns are excluded from features
    assert "target-class" not in cols_5, "target-class must not be in feature columns."
    assert "target-class-name" not in cols_5, "target-class-name must not be in feature columns."

    audit_5 = audit_single_dataset(df_5, cols_5, "imbalanced-5")
    audit_10 = audit_single_dataset(df_10, cols_10, "imbalanced-10")
    comparison_df = build_comparison_table(audit_5, audit_10)

    dup_5 = row_duplication_summary(df_5, cols_5, "imbalanced-5")
    dup_10 = row_duplication_summary(df_10, cols_10, "imbalanced-10")

    # Save audit outputs
    audit_5.to_csv(args.out_dir / "audit_engineered_5pct.csv", index=False)
    audit_10.to_csv(args.out_dir / "audit_engineered_10pct.csv", index=False)
    comparison_df.to_csv(args.out_dir / "comparison_engineered_5pct_vs_10pct.csv", index=False)

    summary_payload = {
        "feature_count": len(cols_5),
        "features_used": cols_5,
        "target_columns_excluded": TARGET_COLUMNS,
        "row_duplication": {
            "imbalanced-5": dup_5,
            "imbalanced-10": dup_10,
        },
        "any_inf_5pct": int(audit_5["inf_count"].sum() > 0),
        "any_inf_10pct": int(audit_10["inf_count"].sum() > 0),
        "any_negative_5pct": audit_5[audit_5["negative_count"] > 0]["feature"].tolist(),
        "any_negative_10pct": audit_10[audit_10["negative_count"] > 0]["feature"].tolist(),
    }

    with open(args.out_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print("Feature Quality Audit completed successfully.")
    print(f"Audited feature count (excluding target-class): {len(cols_5)}")
    print("Row duplication summary:")
    print(json.dumps(summary_payload["row_duplication"], indent=2))
    print(f"Reports saved to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
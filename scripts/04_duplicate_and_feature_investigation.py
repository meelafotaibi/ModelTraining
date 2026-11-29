import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMNS = ["target-class", "target-class-name"]

DEFAULT_RARE_FEATURES = [
    "driver-related",
    "network-related",
    "Process_Create",
    "Pipe_Created",
    "extension_similarity",
]


def load_engineered_from_zip(zip_path: Path, inner_csv_name: str) -> pd.DataFrame:
    """Load an engineered CSV directly from inside a ZIP archive."""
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
    """Return the engineered feature columns and guard against target leakage."""
    feature_cols = [c for c in df.columns if c not in TARGET_COLUMNS]
    leaked = [c for c in feature_cols if "target" in c.lower() or "class" in c.lower()]
    if leaked:
        raise ValueError(f"Potential target/class columns found in features: {leaked}")
    return feature_cols


def investigate_duplicates(df: pd.DataFrame, feature_cols: list[str], label: str) -> dict:
    """Q1 & Q2: Count repeated feature groups and conflicting-label groups."""
    total_rows = int(len(df))
    group_id = df.groupby(feature_cols, dropna=False, sort=False).ngroup().to_numpy()
    num_groups = int(group_id.max() + 1) if total_rows > 0 else 0

    counts_per_group = np.bincount(group_id, minlength=num_groups)
    repeated_group_count = int((counts_per_group > 1).sum())

    t_series = df["target-class"].to_numpy()
    benign_counts = np.bincount(group_id, weights=(t_series == 0).astype(int), minlength=num_groups)
    mal_counts = np.bincount(group_id, weights=(t_series == 1).astype(int), minlength=num_groups)

    conflict_group_mask = (benign_counts > 0) & (mal_counts > 0)
    conflict_groups = int(conflict_group_mask.sum())

    row_has_conflict = conflict_group_mask[group_id]
    conflict_total_rows = int(row_has_conflict.sum())
    conflict_benign_rows = int(((row_has_conflict) & (t_series == 0)).sum())
    conflict_mal_rows = int(((row_has_conflict) & (t_series == 1)).sum())

    total_benign = int((t_series == 0).sum())
    total_mal = int((t_series == 1).sum())

    return {
        "dataset": label,
        "total_rows": total_rows,
        "unique_feature_combinations": num_groups,
        "repeated_feature_combinations_count_gt_1": repeated_group_count,
        "rows_in_repeated_feature_combinations": int((counts_per_group[group_id] > 1).sum()),
        "max_rows_in_single_feature_combination": int(counts_per_group.max()) if num_groups > 0 else 0,
        "conflicting_feature_combinations_count": conflict_groups,
        "conflicting_rows_total": conflict_total_rows,
        "conflicting_rows_pct_of_dataset": round((conflict_total_rows / total_rows) * 100.0, 4) if total_rows else 0.0,
        "conflicting_benign_rows": conflict_benign_rows,
        "conflicting_benign_pct_within_benign": round((conflict_benign_rows / total_benign) * 100.0, 4) if total_benign else 0.0,
        "conflicting_ransomware_rows": conflict_mal_rows,
        "conflicting_ransomware_pct_within_ransomware": round((conflict_mal_rows / total_mal) * 100.0, 4) if total_mal else 0.0,
    }


def investigate_rare_features(
    df: pd.DataFrame,
    rare_cols: list[str],
    label: str,
    zero_pct_threshold: float = 95.0,
) -> pd.DataFrame:
    """Q3: Compare rate of non-zero / ==1 values in Ransomware (1) vs Benign (0)."""
    benign = df[df["target-class"] == 0]
    mal = df[df["target-class"] == 1]

    n_all = len(df)
    n_benign = len(benign)
    n_mal = len(mal)

    candidate_cols = list(dict.fromkeys([c for c in rare_cols if c in df.columns]))
    for c in df.columns:
        if c in TARGET_COLUMNS or c in candidate_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            z_pct = ((df[c] == 0).sum() / n_all) * 100.0 if n_all else 0.0
            if z_pct >= zero_pct_threshold:
                candidate_cols.append(c)

    rows = []
    for col in candidate_cols:
        s_all = df[col]
        s_b = benign[col]
        s_m = mal[col]

        all_eq1 = int((s_all == 1).sum())
        all_gt0 = int((s_all > 0).sum())
        b_eq1 = int((s_b == 1).sum())
        m_eq1 = int((s_m == 1).sum())
        b_gt0 = int((s_b > 0).sum())
        m_gt0 = int((s_m > 0).sum())

        b_eq1_rate_pct = (b_eq1 / n_benign * 100.0) if n_benign else 0.0
        m_eq1_rate_pct = (m_eq1 / n_mal * 100.0) if n_mal else 0.0
        rate_ratio_eq1 = (m_eq1_rate_pct / b_eq1_rate_pct) if b_eq1_rate_pct > 0 else np.inf

        rows.append(
            {
                "dataset": label,
                "feature": col,
                "overall_zero_pct": round(((s_all == 0).sum() / n_all * 100.0) if n_all else 0.0, 4),
                "overall_eq_1_count": all_eq1,
                "overall_gt_0_count": all_gt0,
                "benign_eq_1_count": b_eq1,
                "benign_eq_1_rate_pct": round(b_eq1_rate_pct, 4),
                "ransomware_eq_1_count": m_eq1,
                "ransomware_eq_1_rate_pct": round(m_eq1_rate_pct, 4),
                "ransomware_to_benign_rate_ratio_eq_1": (
                    round(rate_ratio_eq1, 4) if np.isfinite(rate_ratio_eq1) else "inf"
                ),
                "benign_gt_0_count": b_gt0,
                "ransomware_gt_0_count": m_gt0,
            }
        )

    return pd.DataFrame(rows)


def investigate_ratio_extremes(
    df: pd.DataFrame,
    label: str,
    ratio_col: str = "process_vs_parent_freq_ratio",
) -> dict:
    """Q4: Inspect extreme values of process_vs_parent_freq_ratio across classes."""
    if ratio_col not in df.columns:
        return {"dataset": label, "error": f"Column '{ratio_col}' not found."}

    s = pd.to_numeric(df[ratio_col], errors="coerce")
    t = df["target-class"]

    percentiles = [50, 75, 90, 95, 99, 99.5, 99.9]
    pct_values = {f"p{p}": float(np.nanpercentile(s, p)) for p in percentiles}

    thresholds = [1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]
    threshold_breakdown = {}
    for th in thresholds:
        mask = s > th
        n_over = int(mask.sum())
        n_over_b = int((mask & (t == 0)).sum())
        n_over_m = int((mask & (t == 1)).sum())
        n_b = int((t == 0).sum())
        n_m = int((t == 1).sum())
        threshold_breakdown[f"gt_{th:g}"] = {
            "total_rows": n_over,
            "benign_rows": n_over_b,
            "benign_rate_within_benign_pct": round((n_over_b / n_b * 100.0) if n_b else 0.0, 4),
            "ransomware_rows": n_over_m,
            "ransomware_rate_within_ransomware_pct": round((n_over_m / n_m * 100.0) if n_m else 0.0, 4),
        }

    top_rows = (
        df.assign(_ratio=s)
        .sort_values("_ratio", ascending=False)
        .head(15)[[
            ratio_col,
            "target-class",
            "target-class-name",
            "process_name_length",
            "path_length",
            "file_name_entropy",
        ]]
    )

    class_stats = {}
    for cls_val, cls_name in [(0, "benign_0"), (1, "ransomware_1")]:
        sub = s[t == cls_val]
        class_stats[cls_name] = {
            "count": int(len(sub)),
            "mean": float(sub.mean()),
            "std": float(sub.std(ddof=1)),
            "median": float(sub.median()),
            "min": float(sub.min()),
            "max": float(sub.max()),
        }

    return {
        "dataset": label,
        "feature": ratio_col,
        "overall_min": float(s.min()),
        "overall_max": float(s.max()),
        "percentiles": pct_values,
        "class_stats": class_stats,
        "threshold_breakdown": threshold_breakdown,
        "top_15_rows": top_rows.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4: Duplicate Groups, Rare Features, and Ratio Extremes Investigation"
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(r"data\extracted\JamilIsp-RADAR-cb0c4c2"),
        help="Base directory containing ZIP archives",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"reports\feature_investigation"),
        help="Directory to save investigation outputs",
    )
    parser.add_argument(
        "--zero-pct-threshold",
        type=float,
        default=95.0,
        help="Auto-include numeric features with zero percentage >= this threshold",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("imbalanced-5", args.base_dir / "dataset-imbalanced-5.zip", "dataset-imbalanced-5-engineered.csv"),
        ("imbalanced-10", args.base_dir / "dataset-imbalanced-10.zip", "dataset-imbalanced-10-engineered.csv"),
    ]

    dup_summary = {}
    rare_tables = []
    ratio_summary = {}

    for label, zip_path, inner_csv in datasets:
        df = load_engineered_from_zip(zip_path, inner_csv)
        feature_cols = get_feature_columns(df)

        assert "target-class" not in feature_cols
        assert "target-class-name" not in feature_cols

        dup_summary[label] = investigate_duplicates(df, feature_cols, label)
        rare_df = investigate_rare_features(
            df,
            rare_cols=DEFAULT_RARE_FEATURES,
            label=label,
            zero_pct_threshold=args.zero_pct_threshold,
        )
        rare_tables.append(rare_df)
        ratio_summary[label] = investigate_ratio_extremes(df, label)

    rare_combined = pd.concat(rare_tables, ignore_index=True)
    rare_combined.to_csv(args.out_dir / "rare_features_by_class.csv", index=False)

    report_payload = {
        "questions_answered": [
            "1. How many feature combinations are actually repeated?",
            "2. How many repeated feature combinations have conflicting target-class labels?",
            "3. How do rare features (e.g., driver-related, network-related) behave in Ransomware vs. Benign?",
            "4. What are the extreme values in process_vs_parent_freq_ratio and their rates per class?",
        ],
        "duplicate_and_conflict_investigation": dup_summary,
        "ratio_extremes_investigation": ratio_summary,
    }

    with open(args.out_dir / "investigation_report.json", "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2, ensure_ascii=False)

    print("Investigation completed successfully.")
    print("Saved:")
    print(f"  - {(args.out_dir / 'rare_features_by_class.csv').resolve()}")
    print(f"  - {(args.out_dir / 'investigation_report.json').resolve()}")


if __name__ == "__main__":
    main()
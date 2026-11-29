import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

TARGET_CLASS_COL = "target-class"
TARGET_NAME_COL = "target-class-name"


def load_csv_from_zip(zip_path: Path, inner_csv_name: str) -> pd.DataFrame:
    """Load target columns from a CSV file directly inside a ZIP archive."""
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP archive not found: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        if inner_csv_name not in zf.namelist():
            raise KeyError(
                f"Inner file '{inner_csv_name}' not found in '{zip_path}'. "
                f"Available files: {zf.namelist()}"
            )
        with zf.open(inner_csv_name) as csv_file:
            return pd.read_csv(csv_file, usecols=[TARGET_CLASS_COL, TARGET_NAME_COL])


def breakdown_single_dataset(df: pd.DataFrame, dataset_label: str) -> pd.DataFrame:
    """Compute row counts and percentages per target-class-name within a dataset."""
    total_rows = int(len(df))
    grouped = (
        df.groupby([TARGET_CLASS_COL, TARGET_NAME_COL], dropna=False)
        .size()
        .reset_index(name="row_count")
        .sort_values([TARGET_CLASS_COL, "row_count"], ascending=[True, False])
        .reset_index(drop=True)
    )

    class_totals = df.groupby(TARGET_CLASS_COL, dropna=False).size().to_dict()

    grouped["dataset"] = dataset_label
    grouped["pct_of_dataset"] = grouped["row_count"].apply(
        lambda c: round((c / total_rows) * 100.0, 4) if total_rows else 0.0
    )
    grouped["pct_within_target_class"] = grouped.apply(
        lambda r: round((r["row_count"] / class_totals[r[TARGET_CLASS_COL]]) * 100.0, 4)
        if class_totals.get(r[TARGET_CLASS_COL], 0)
        else 0.0,
        axis=1,
    )
    return grouped[[
        "dataset",
        TARGET_CLASS_COL,
        TARGET_NAME_COL,
        "row_count",
        "pct_of_dataset",
        "pct_within_target_class",
    ]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 05: Target Class and target-class-name Breakdown for 5% and 10%"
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
        default=Path(r"reports\target_breakdown"),
        help="Output directory for target breakdown reports",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    df_5 = load_csv_from_zip(
        args.base_dir / "dataset-imbalanced-5.zip",
        "dataset-imbalanced-5-engineered.csv",
    )
    df_10 = load_csv_from_zip(
        args.base_dir / "dataset-imbalanced-10.zip",
        "dataset-imbalanced-10-engineered.csv",
    )

    bd_5 = breakdown_single_dataset(df_5, "imbalanced-5")
    bd_10 = breakdown_single_dataset(df_10, "imbalanced-10")

    combined = pd.concat([bd_5, bd_10], ignore_index=True)

    names_5 = set(df_5[TARGET_NAME_COL].dropna().unique())
    names_10 = set(df_10[TARGET_NAME_COL].dropna().unique())

    only_in_5 = sorted(names_5 - names_10)
    only_in_10 = sorted(names_10 - names_5)
    common_names = sorted(names_5 & names_10)

    comp_df = pd.merge(
        bd_5[[TARGET_CLASS_COL, TARGET_NAME_COL, "row_count", "pct_of_dataset"]],
        bd_10[[TARGET_CLASS_COL, TARGET_NAME_COL, "row_count", "pct_of_dataset"]],
        on=[TARGET_CLASS_COL, TARGET_NAME_COL],
        how="outer",
        suffixes=("_5pct", "_10pct"),
    )
    comp_df["row_count_5pct"] = comp_df["row_count_5pct"].fillna(0).astype(int)
    comp_df["row_count_10pct"] = comp_df["row_count_10pct"].fillna(0).astype(int)
    comp_df["row_diff_10_minus_5"] = comp_df["row_count_10pct"] - comp_df["row_count_5pct"]
    comp_df = comp_df.sort_values(
        [TARGET_CLASS_COL, "row_count_10pct", "row_count_5pct"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    bd_5.to_csv(args.out_dir / "target_breakdown_5pct.csv", index=False)
    bd_10.to_csv(args.out_dir / "target_breakdown_10pct.csv", index=False)
    combined.to_csv(args.out_dir / "target_breakdown_combined.csv", index=False)
    comp_df.to_csv(args.out_dir / "target_class_name_comparison_5pct_vs_10pct.csv", index=False)

    summary = {
        "imbalanced-5": {
            "total_rows": int(len(df_5)),
            "target_class_counts": df_5[TARGET_CLASS_COL].value_counts().to_dict(),
            "unique_target_class_name_count": int(len(names_5)),
        },
        "imbalanced-10": {
            "total_rows": int(len(df_10)),
            "target_class_counts": df_10[TARGET_CLASS_COL].value_counts().to_dict(),
            "unique_target_class_name_count": int(len(names_10)),
        },
        "comparison": {
            "common_values_count": int(len(common_names)),
            "only_in_5pct": only_in_5,
            "only_in_10pct": only_in_10,
        },
    }

    with open(args.out_dir / "target_breakdown_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Target class breakdown completed successfully.")
    print(f"Unique target-class-name values in 5%: {len(names_5)} | in 10%: {len(names_10)}")
    print(f"Values only in 10% ({len(only_in_10)}): {only_in_10}")
    print(f"Values only in 5% ({len(only_in_5)}): {only_in_5}")
    print(f"Reports saved to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()

from pathlib import Path
import json
import zipfile

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    BASE_DIR
    / "data"
    / "extracted"
    / "JamilIsp-RADAR-cb0c4c2"
)

OUTPUT_DIR = BASE_DIR / "reports" / "leakage_split_design" / "final_splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "imbalanced-5": {
        "zip": DATA_DIR / "dataset-imbalanced-5.zip",
        "csv": "dataset-imbalanced-5-engineered.csv",
    },
    "imbalanced-10": {
        "zip": DATA_DIR / "dataset-imbalanced-10.zip",
        "csv": "dataset-imbalanced-10-engineered.csv",
    },
}

TARGET_COL = "target-class"
NAME_COL = "target-class-name"
RATIO_FEATURE = "process_vs_parent_freq_ratio"

SPLIT_NAMES = ["train", "validation", "test"]
SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

RANDOM_SEED = 42


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(zip_path, csv_name):
    print(f"\nLoading {zip_path.name}...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        matches = [
            name for name in zf.namelist()
            if name.endswith(csv_name)
        ]

        if not matches:
            raise FileNotFoundError(
                f"{csv_name} was not found inside {zip_path}"
            )

        member = matches[0]
        print(f"ZIP member: {member}")

        with zf.open(member) as file:
            df = pd.read_csv(file)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    required = {TARGET_COL, NAME_COL}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[TARGET_COL].isna().any():
        raise ValueError("Missing target-class values detected.")

    if df[NAME_COL].isna().any():
        raise ValueError("Missing target-class-name values detected.")

    return df


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

def get_feature_sets(df):
    excluded = {TARGET_COL, NAME_COL}

    all_features = [
        col for col in df.columns
        if col not in excluded
    ]

    if RATIO_FEATURE not in all_features:
        raise ValueError(
            f"Expected feature not found: {RATIO_FEATURE}"
        )

    track_a = [
        col for col in all_features
        if col != RATIO_FEATURE
    ]

    track_b = all_features.copy()

    return {
        "Track-A": track_a,
        "Track-B": track_b,
    }


# ============================================================
# GROUPED GOODWARE SPLITTING
# ============================================================

def assign_groups_to_splits(group_sizes):
    """
    Assign complete Goodware feature-signature groups
    to train, validation, and test.

    No signature group is divided across splits.
    """

    total_rows = int(group_sizes.sum())

    targets = {
        name: total_rows * ratio
        for name, ratio in SPLIT_RATIOS.items()
    }

    current = {
        name: 0
        for name in SPLIT_NAMES
    }

    assignments = {}

    # Largest groups first.
    ordered_groups = (
        group_sizes
        .sort_values(ascending=False, kind="stable")
    )

    for group_id, group_size in ordered_groups.items():
        group_size = int(group_size)

        best_split = None
        best_score = None

        for split_name in SPLIT_NAMES:
            proposed = current.copy()
            proposed[split_name] += group_size

            score = sum(
                (
                    (proposed[name] - targets[name])
                    / max(targets[name], 1)
                ) ** 2
                for name in SPLIT_NAMES
            )

            if best_score is None or score < best_score:
                best_score = score
                best_split = split_name

        assignments[group_id] = best_split
        current[best_split] += group_size

    return assignments


def split_goodware(goodware, feature_columns):
    """
    Group Goodware rows by their complete feature signature.
    Identical signatures must remain in the same split.
    """

    signatures = pd.util.hash_pandas_object(
        goodware[feature_columns],
        index=False,
    )

    grouped = goodware.copy()
    grouped["_signature_id"] = signatures.to_numpy()

    group_sizes = grouped.groupby(
        "_signature_id",
        sort=False,
    ).size()

    assignments = assign_groups_to_splits(group_sizes)

    grouped["_split"] = grouped["_signature_id"].map(assignments)

    if grouped["_split"].isna().any():
        raise RuntimeError("Some Goodware groups were not assigned.")

    return {
        split_name: grouped[
            grouped["_split"] == split_name
        ].drop(columns=["_signature_id", "_split"])
        for split_name in SPLIT_NAMES
    }


# ============================================================
# SPLIT CREATION
# ============================================================

def create_splits(df, feature_columns):
    goodware = df[df[TARGET_COL] == 0].copy()
    ransomware = df[df[TARGET_COL] == 1].copy()

    if goodware.empty or ransomware.empty:
        raise ValueError("Both Goodware and Ransomware are required.")

    goodware_splits = split_goodware(
        goodware,
        feature_columns,
    )

    # All ransomware samples are reserved for final testing.
    test_data = pd.concat(
        [goodware_splits["test"], ransomware],
        ignore_index=True,
    )

    return {
        "train": goodware_splits["train"],
        "validation": goodware_splits["validation"],
        "test": test_data,
    }


# ============================================================
# VALIDATION
# ============================================================

def get_signature_set(df, feature_columns):
    hashes = pd.util.hash_pandas_object(
        df[feature_columns],
        index=False,
    )
    return set(hashes.tolist())


def validate_splits(splits, feature_columns):
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    # Training and validation must contain Goodware only.
    assert (train[TARGET_COL] == 0).all()
    assert (validation[TARGET_COL] == 0).all()

    # Test must contain all ransomware rows.
    test_ransomware = test[test[TARGET_COL] == 1]

    # Check that Goodware signatures do not overlap.
    train_signatures = get_signature_set(
        train, feature_columns
    )
    validation_signatures = get_signature_set(
        validation, feature_columns
    )

    test_goodware = test[test[TARGET_COL] == 0]
    test_signatures = get_signature_set(
        test_goodware, feature_columns
    )

    overlaps = {
        "train_vs_validation": len(
            train_signatures & validation_signatures
        ),
        "train_vs_test": len(
            train_signatures & test_signatures
        ),
        "validation_vs_test": len(
            validation_signatures & test_signatures
        ),
    }

    if any(overlaps.values()):
        raise RuntimeError(
            f"Goodware signature overlap detected: {overlaps}"
        )

    return {
        "overlaps": overlaps,
        "ransomware_test_rows": len(test_ransomware),
        "ransomware_test_samples": (
            test_ransomware[NAME_COL].nunique()
        ),
        "goodware_train_rows": len(train),
        "goodware_validation_rows": len(validation),
        "goodware_test_rows": len(test_goodware),
    }


# ============================================================
# REPORTING
# ============================================================

def create_summary(splits, dataset_name, track_name):
    records = []

    for split_name, split_df in splits.items():
        benign_count = int(
            (split_df[TARGET_COL] == 0).sum()
        )
        ransomware_count = int(
            (split_df[TARGET_COL] == 1).sum()
        )

        malware = split_df[
            split_df[TARGET_COL] == 1
        ]

        records.append({
            "dataset": dataset_name,
            "track": track_name,
            "split": split_name,
            "total_rows": len(split_df),
            "goodware_rows": benign_count,
            "ransomware_rows": ransomware_count,
            "ransomware_samples": (
                malware[NAME_COL].nunique()
            ),
            "ransomware_families": (
                malware[NAME_COL]
                .str.split("-", n=1)
                .str[0]
                .nunique()
            ),
        })

    return records


def save_family_inventory(test_df, output_path):
    malware = test_df[
        test_df[TARGET_COL] == 1
    ].copy()

    inventory = (
        malware.groupby(NAME_COL)
        .size()
        .reset_index(name="row_count")
    )

    inventory["family"] = (
        inventory[NAME_COL]
        .str.split("-", n=1)
        .str[0]
    )

    inventory = inventory[
        ["family", NAME_COL, "row_count"]
    ].sort_values(
        ["family", "row_count"],
        ascending=[True, False],
    )

    inventory.to_csv(output_path, index=False)


# ============================================================
# MAIN
# ============================================================

def main():
    all_summaries = []
    all_audits = []

    for dataset_name, config in DATASETS.items():
        df = load_dataset(
            config["zip"],
            config["csv"],
        )

        feature_sets = get_feature_sets(df)

        for track_name, features in feature_sets.items():
            print(
                f"\nCreating {track_name} "
                f"for {dataset_name}..."
            )

            splits = create_splits(df, features)

            audit = validate_splits(
                splits,
                features,
            )

            print("\nSplit summary:")

            for split_name, split_df in splits.items():
                print(
                    f"{split_name:12} "
                    f"Total={len(split_df):,} "
                    f"Goodware={(split_df[TARGET_COL] == 0).sum():,} "
                    f"Ransomware={(split_df[TARGET_COL] == 1).sum():,}"
                )

            print("\nOverlap audit:")
            print(audit["overlaps"])

            print(
                "Ransomware samples in test:",
                audit["ransomware_test_samples"],
            )

            prefix = f"{dataset_name}_{track_name}"

            for split_name, split_df in splits.items():
                output_file = (
                    OUTPUT_DIR
                    / f"{prefix}_{split_name}.csv"
                )

                split_df.to_csv(
                    output_file,
                    index=False,
                )

                print(f"Saved: {output_file.name}")

            inventory_file = (
                OUTPUT_DIR
                / f"{prefix}_test_ransomware_inventory.csv"
            )

            save_family_inventory(
                splits["test"],
                inventory_file,
            )

            all_summaries.extend(
                create_summary(
                    splits,
                    dataset_name,
                    track_name,
                )
            )

            all_audits.append({
                "dataset": dataset_name,
                "track": track_name,
                **audit,
            })

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(
        OUTPUT_DIR / "final_split_summary.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "final_split_audit.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            all_audits,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("FINAL ONE-CLASS SPLIT DESIGN COMPLETED")
    print("=" * 65)
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nTrack A: 20 features")
    print("Track B: 21 features")
    print("Training: Goodware only")
    print("Validation: Goodware only")
    print("Testing: Goodware + all Ransomware samples")
    print("Goodware signature overlap: zero")


if __name__ == "__main__":
    main()

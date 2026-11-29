# Data Cleaning Decisions

## Scope
The cleaning stage processes the engineered CSV datasets from RADAR:
- Imbalanced-5
- Imbalanced-10

## Applied actions
- Read source CSV files directly from their nested ZIP archives.
- Validated the expected 21 engineered features and two target columns.
- Validated numeric feature types and finite values.
- Validated binary feature values.
- Validated target labels and Goodware metadata consistency.
- Preserved the original column order.

## Non-destructive decisions
- No rows were removed.
- Duplicate rows were retained.
- Conflicting feature signatures were retained.
- Rare features were retained.
- No missing-value imputation was applied.
- No outlier clipping or removal was applied.
- No feature scaling or normalization was applied.
- target-class was preserved as the target label.
- target-class-name was preserved as metadata and must not be used as a model feature.
- process_vs_parent_freq_ratio was retained in the canonical cleaned dataset and flagged for separate leakage review.

## Output
Cleaned CSV files are saved under data/cleaned.
Audit reports are saved under reports/data_cleaning.

Original ZIP archives and extracted source files are not modified.

# RADAR Conflicting Label Investigation

This report investigates identical feature signatures associated with multiple label combinations.

No source data was modified.

Feature signatures use pandas 64-bit row hashes over all non-label columns. Hash collisions are theoretically possible, although unlikely.

## Dataset summaries

### drift-engineered

- Rows: 484,753
- Feature columns: 21
- Label columns: target-class, target
- Distinct feature signatures: 26,787
- Distinct signature/label combinations: 35,774
- Conflicting feature groups: 3,100
- Binary-class conflict groups: 1,486
- Family-only conflict groups: 1,614
- Other label conflict groups: 0
- Rows inside conflicting groups: 177,463
- Example groups exported: 25

### drift-fasttext

- Rows: 484,753
- Feature columns: 48
- Label columns: target-class, target-class-name
- Distinct feature signatures: 470,383
- Distinct signature/label combinations: 470,383
- Conflicting feature groups: 0
- Binary-class conflict groups: 0
- Family-only conflict groups: 0
- Other label conflict groups: 0
- Rows inside conflicting groups: 0
- Example groups exported: 0

### drift-all

- Rows: 484,753
- Feature columns: 69
- Label columns: target-class, target-class-name
- Distinct feature signatures: 470,747
- Distinct signature/label combinations: 470,747
- Conflicting feature groups: 0
- Binary-class conflict groups: 0
- Family-only conflict groups: 0
- Other label conflict groups: 0
- Rows inside conflicting groups: 0
- Example groups exported: 0

### imbalanced-5-engineered

- Rows: 333,420
- Feature columns: 21
- Label columns: target-class, target-class-name
- Distinct feature signatures: 38,057
- Distinct signature/label combinations: 41,369
- Conflicting feature groups: 1,486
- Binary-class conflict groups: 1,008
- Family-only conflict groups: 478
- Other label conflict groups: 0
- Rows inside conflicting groups: 43,055
- Example groups exported: 25

### imbalanced-5-fasttext

- Rows: 333,420
- Feature columns: 48
- Label columns: target-class, target-class-name
- Distinct feature signatures: 313,621
- Distinct signature/label combinations: 313,623
- Conflicting feature groups: 2
- Binary-class conflict groups: 1
- Family-only conflict groups: 1
- Other label conflict groups: 0
- Rows inside conflicting groups: 4
- Example groups exported: 2

### imbalanced-10-engineered

- Rows: 350,604
- Feature columns: 21
- Label columns: target-class, target-class-name
- Distinct feature signatures: 39,202
- Distinct signature/label combinations: 47,077
- Conflicting feature groups: 3,660
- Binary-class conflict groups: 2,759
- Family-only conflict groups: 901
- Other label conflict groups: 0
- Rows inside conflicting groups: 64,282
- Example groups exported: 25

### imbalanced-10-fasttext

- Rows: 350,604
- Feature columns: 48
- Label columns: target-class, target-class-name
- Distinct feature signatures: 330,686
- Distinct signature/label combinations: 330,696
- Conflicting feature groups: 10
- Binary-class conflict groups: 6
- Family-only conflict groups: 4
- Other label conflict groups: 0
- Rows inside conflicting groups: 32
- Example groups exported: 10

## Interpretation

- Binary-class conflicts: the same feature signature has both Goodware and Ransomware labels.
- Family-only conflicts: the binary class agrees, but the family label differs.
- Rows inside conflicting groups: all rows belonging to groups with multiple label combinations.
- This differs from counting only later rows that disagree with the first observed label.
- Feature signatures include every non-label column in the corresponding representation.
- No rows were deleted or modified.

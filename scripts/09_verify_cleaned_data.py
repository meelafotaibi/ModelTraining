
import zipfile
import io
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "extracted" / "JamilIsp-RADAR-cb0c4c2"
CLEANED = ROOT / "data" / "cleaned"

all_passed = True

for tag in ["5", "10"]:
    print(f"\n===== VERIFY IMBALANCED-{tag} =====")

    zip_path = SOURCE / f"dataset-imbalanced-{tag}.zip"
    member = f"dataset-imbalanced-{tag}-engineered.csv"
    output = CLEANED / f"imbalanced-{tag}_engineered_cleaned.csv"

    with zipfile.ZipFile(zip_path) as archive:
        original_bytes = archive.read(member)

    original = pd.read_csv(
        io.BytesIO(original_bytes),
        low_memory=False
    )

    cleaned = pd.read_csv(output, low_memory=False)

    checks = {
        "Same shape": original.shape == cleaned.shape,
        "Same columns": list(original.columns) == list(cleaned.columns),
        "Exact values preserved": original.equals(cleaned),
    }

    for check, result in checks.items():
        print(f"{check}: {result}")

    passed = all(checks.values())
    print("Dataset verification:", "PASSED" if passed else "FAILED")

    if not passed:
        all_passed = False

if not all_passed:
    raise RuntimeError("One or more datasets failed verification.")

print("\nALL DATASETS VERIFIED SUCCESSFULLY")

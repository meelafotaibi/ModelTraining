
import zipfile
import pandas as pd
from pathlib import Path

archive = Path(
    "data/extracted/JamilIsp-RADAR-cb0c4c2/dataset-drift.zip"
)

filename = "dataset-drift-fasttext.csv"
chunk_size = 25000
start = 0

with zipfile.ZipFile(archive, "r") as z:
    with z.open(filename) as f:
        for chunk in pd.read_csv(
            f,
            chunksize=chunk_size,
            low_memory=False
        ):
            end = start + len(chunk)

            print("\n" + "=" * 65)
            print(f"ROWS: {start} to {end - 1}")
            print("TOTAL:", len(chunk))

            if "target-class-name" in chunk.columns:
                print("\nCLASS / FAMILY DISTRIBUTION:")
                print(
                    chunk["target-class-name"]
                    .value_counts(dropna=False)
                    .to_string()
                )

            if "@timestamp" in chunk.columns:
                print("\nTIMESTAMP RANGE:")
                print("FIRST:", chunk["@timestamp"].iloc[0])
                print("LAST: ", chunk["@timestamp"].iloc[-1])

            start = end

print("\nTOTAL ROWS:", start)
print("DRIFT SEQUENCE PROFILE COMPLETED")

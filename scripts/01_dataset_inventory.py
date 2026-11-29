from datetime import datetime
import json
import logging
from pathlib import Path
import zipfile
import pandas as pd


def setup_logger(log_dir: Path) -> logging.Logger:
    """Configure console and file logging for reproducible execution."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"01_dataset_inventory_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger("phase1_inventory")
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


def extract_outer_archive(zip_path: Path, extract_dir: Path, logger: logging.Logger) -> None:
    """Safely extract only the outer zip archive using relative_to() and resume if incomplete."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Original archive not found at: {zip_path}")

    extract_dir.mkdir(parents=True, exist_ok=True)
    resolved_base = extract_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        missing_members = []

        for member in members:
            target_path = (extract_dir / member.filename).resolve()

            # Guard against Zip Slip path traversal
            try:
                target_path.relative_to(resolved_base)
            except ValueError as exc:
                raise RuntimeError(f"Unsafe zip member path detected: {member.filename}") from exc

            if member.is_dir():
                if not target_path.exists():
                    missing_members.append(member)
            else:
                if not target_path.exists() or target_path.stat().st_size != member.file_size:
                    missing_members.append(member)

        if not missing_members:
            logger.info(
                "All outer archive files and directories are already present and match expected sizes. "
                "Skipping extraction."
            )
            return

        logger.info(
            f"Extracting {len(missing_members)} missing or incomplete item(s) to '{extract_dir}'..."
        )
        for member in missing_members:
            zf.extract(member, path=extract_dir)
        logger.info("Outer archive extraction completed.")


def inspect_nested_zip(zip_file: Path, logger: logging.Logger) -> tuple[int, str, str]:
    """Inspect inner files of a nested zip via metadata only without extracting to disk."""
    try:
        with zipfile.ZipFile(zip_file, "r") as zf:
            members = [m for m in zf.infolist() if not m.is_dir()]
            count = len(members)
            ext_counts: dict[str, int] = {}
            sample_names: list[str] = []

            for m in members:
                ext = Path(m.filename).suffix.lower() or "<no_ext>"
                ext_counts[ext] = ext_counts.get(ext, 0) + 1
                if len(sample_names) < 8:
                    sample_names.append(f"{m.filename} ({m.file_size} B)")

            summary = f"inner_files={count}; extensions={json.dumps(ext_counts)}; samples={sample_names}"
            return count, "inspected_zip_metadata", summary
    except zipfile.BadZipFile as exc:
        logger.error(f"Corrupt zip file '{zip_file}': {exc}")
        return 0, "error_bad_zip", f"BadZipFile: {exc}"
    except Exception as exc:
        logger.error(f"Failed inspecting zip '{zip_file}': {exc}")
        return 0, "error_inspection", str(exc)


def infer_role_hypothesis(rel_path_str: str, file_name: str, suffix: str) -> str:
    """Assign a tentative role hypothesis until verified against README and actual file contents."""
    p = rel_path_str.lower().replace("\\", "/")
    n = file_name.lower()

    if n == "readme.md":
        return "hypothesis: dataset_documentation"
    if suffix in {".py", ".ipynb"}:
        return "hypothesis: reference_or_generation_script"
    if "drift" in p or "drift" in n:
        return "hypothesis: concept_or_data_drift_set"
    if "imbalanced" in p or "imbalanced" in n:
        return "hypothesis: candidate_imbalanced_dataset"
    if "raw logs" in p or "raw" in n or "goodware" in n or "ransomware" in n:
        return "hypothesis: raw_or_source_logs"
    if suffix in {".csv", ".parquet", ".json", ".txt", ".xlsx"}:
        return "hypothesis: tabular_or_text_data_file"
    return "hypothesis: other_or_metadata"


def build_inventory(extracted_dir: Path, logger: logging.Logger) -> pd.DataFrame:
    """Walk the extracted directory and build the dataset inventory table without modifying data."""
    if not extracted_dir.exists():
        raise FileNotFoundError(f"Extracted directory does not exist: {extracted_dir}")

    rows = []
    all_paths = sorted(extracted_dir.rglob("*"), key=lambda x: str(x).lower())

    for path in all_paths:
        rel_path = path.relative_to(extracted_dir)
        is_dir = path.is_dir()
        file_type = "directory" if is_dir else (path.suffix.lower() if path.suffix else "<no_ext>")

        try:
            file_size = 0 if is_dir else path.stat().st_size
        except OSError as exc:
            logger.warning(f"Could not read size for '{path}': {exc}")
            file_size = -1

        contained_files = ""
        status = "listed_directory" if is_dir else "listed_file"
        notes = ""

        if not is_dir and path.suffix.lower() == ".zip":
            count, status, zip_details = inspect_nested_zip(path, logger)
            contained_files = count
            notes = zip_details
        elif not is_dir:
            status = "ready_for_inspection"
            notes = f"size_bytes={file_size}"

        role_hypothesis = (
            "directory_container"
            if is_dir
            else infer_role_hypothesis(str(rel_path), path.name, path.suffix.lower())
        )

        rows.append(
            {
                "file_name": path.name,
                "relative_path": str(rel_path),
                "file_type": file_type,
                "file_size_bytes": file_size,
                "contained_files": contained_files,
                "suspected_dataset_role": role_hypothesis,
                "inspection_status": status,
                "notes": notes,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent if script_dir.name == "scripts" else Path.cwd()

    original_zip = project_root / "data" / "original" / "RADAR-v0.0.1-beta.zip"
    extracted_dir = project_root / "data" / "extracted"
    reports_dir = project_root / "reports"
    logs_dir = project_root / "logs"

    logger = setup_logger(logs_dir)
    logger.info("=== Phase 1: Dataset Inventory Started ===")
    logger.info(f"Project root: {project_root}")

    try:
        extract_outer_archive(original_zip, extracted_dir, logger)
        df_inventory = build_inventory(extracted_dir, logger)

        reports_dir.mkdir(parents=True, exist_ok=True)
        output_csv = reports_dir / "01_dataset_inventory.csv"
        df_inventory.to_csv(output_csv, index=False, encoding="utf-8-sig")

        logger.info(f"Saved inventory report to: {output_csv}")
        logger.info(f"Total entries recorded: {len(df_inventory)}")

        non_dir = df_inventory[df_inventory["file_type"] != "directory"]
        print("\n--- Summary by File Type (Non-Directory) ---")
        if not non_dir.empty:
            print(non_dir["file_type"].value_counts().to_string())

        zips_df = df_inventory[df_inventory["file_type"] == ".zip"]
        if not zips_df.empty:
            print("\n--- Nested ZIP Archives ---")
            for _, r in zips_df.iterrows():
                print(f"* {r['relative_path']} -> {r['notes']}")

    except Exception as exc:
        logger.exception(f"Phase 1 failed: {exc}")
        raise


if __name__ == "__main__":
    main()
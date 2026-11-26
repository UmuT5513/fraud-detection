"""Download the Kaggle "Credit Card Fraud Detection" (ULB) dataset into data/.

Usage (from the repository root):
    python -m src.download_data

The raw CSV is git-ignored and must never be committed.
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, RAW_DATA_PATH, TARGET

KAGGLE_DATASET = "mlg-ulb/creditcardfraud"
KAGGLE_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
CSV_NAME = "creditcard.csv"
EXPECTED_ROWS = 284_807
EXPECTED_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", TARGET]


def print_manual_instructions() -> None:
    """Explain how to place the file by hand if the automatic download fails."""
    print("\nAutomatic download failed. Please download the file manually:")
    print(f"  1. Open {KAGGLE_URL} (a free Kaggle account may be required).")
    print("  2. Click 'Download' and unzip the archive.")
    print(f"  3. Put '{CSV_NAME}' here: {RAW_DATA_PATH}")
    print("  4. Run 'python -m src.download_data' again to validate the file.")


def download() -> Path:
    """Download with kagglehub and copy the CSV from its cache into data/."""
    import kagglehub  # imported here so a missing package falls back to manual instructions

    cache_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    source = cache_dir / CSV_NAME
    if not source.is_file():
        raise FileNotFoundError(f"'{CSV_NAME}' not found in kagglehub cache: {cache_dir}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Copy to a temporary name first so an interrupted copy never leaves a broken CSV behind.
    tmp_path = RAW_DATA_PATH.with_suffix(".csv.part")
    shutil.copyfile(source, tmp_path)
    tmp_path.replace(RAW_DATA_PATH)
    return RAW_DATA_PATH


def validate(path: Path) -> bool:
    """Check that the CSV has the expected shape and columns."""
    df = pd.read_csv(path)
    size_mb = path.stat().st_size / 1024**2
    n_fraud = int(df[TARGET].sum()) if TARGET in df.columns else -1
    print(f"File: {path} ({size_mb:.1f} MB)")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns, fraud cases: {n_fraud:,}")

    ok = df.shape[0] == EXPECTED_ROWS and list(df.columns) == EXPECTED_COLS
    if not ok:
        print(f"ERROR: expected {EXPECTED_ROWS:,} rows and columns {EXPECTED_COLS}.")
    return ok


def main() -> int:
    if RAW_DATA_PATH.is_file():
        print(f"'{CSV_NAME}' already exists, skipping download.")
    else:
        print(f"Downloading '{KAGGLE_DATASET}' with kagglehub...")
        try:
            download()
        except Exception as exc:  # network, credentials, missing package, etc.
            print(f"ERROR: {type(exc).__name__}: {exc}")
            print_manual_instructions()
            return 1

    if not validate(RAW_DATA_PATH):
        print("The file looks corrupted or incomplete. Delete it and download again.")
        print_manual_instructions()
        return 1

    print("Data is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

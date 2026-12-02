"""Shared project configuration: the single random seed, file paths and constants.

Every module imports from here. Do not hard-code random_state anywhere else;
always pass SEED from this file.
"""

from pathlib import Path

# Single source of randomness for the whole project (sampling, split, CV, samplers, models).
SEED = 5009

# Paths are resolved relative to the repository root, so scripts work from any working directory.
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "creditcard.csv"
RESULTS_DIR = ROOT_DIR / "results"
CV_RESULTS_PATH = RESULTS_DIR / "cv_results.csv"
TIMINGS_PATH = RESULTS_DIR / "timings.csv"
OOF_DIR = RESULTS_DIR / "oof"
REPORT_DIR = ROOT_DIR / "report"

# Cost of a false alarm (false positive), used later in threshold / cost analysis.
FP_COST = 5

# Data sampling and validation setup.
SAMPLE_SIZE = 50_000
TEST_SIZE = 0.2
N_SPLITS = 5

# Column names.
TARGET = "Class"
SCALE_COLS = ["Time", "Amount"]

# Parallel jobs for cross-validation (-1 = all CPU cores).
N_JOBS = -1

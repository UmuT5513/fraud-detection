"""Shared data loading, train/test split and cross-validation folds.

Everyone must use these functions so that all models see exactly the same
sample, the same split and the same CV folds (all driven by SEED).

Run a quick class-balance check (from the repository root):
    python -m src.data
"""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import N_SPLITS, RAW_DATA_PATH, SAMPLE_SIZE, SEED, TARGET, TEST_SIZE


def load_data() -> pd.DataFrame:
    """Read the raw CSV and return a random sample of SAMPLE_SIZE rows.

    The original row index is kept, so every row can be traced back to the raw file.
    """
    if not RAW_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"{RAW_DATA_PATH} not found. Run 'python -m src.download_data' first."
        )
    df = pd.read_csv(RAW_DATA_PATH)
    return df.sample(n=SAMPLE_SIZE, random_state=SEED)


def get_train_test(df: pd.DataFrame | None = None):
    """Stratified train/test split of the sample.

    Returns X_train, X_test, y_train, y_test. The test set is held out for the
    final evaluation only; model selection must use cross-validation on train.
    """
    if df is None:
        df = load_data()
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def get_cv() -> StratifiedKFold:
    """The shared cross-validation splitter (same folds for every model)."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def print_class_balance(name: str, y: pd.Series) -> None:
    """Print row count, fraud count and fraud rate of a label vector."""
    n_fraud = int(y.sum())
    print(f"{name:<12} rows={len(y):>6,}  fraud={n_fraud:>4}  rate={n_fraud / len(y):.4%}")


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = get_train_test(df)

    print(f"SEED = {SEED}")
    print_class_balance("Sample", df[TARGET])
    print_class_balance("Train", y_train)
    print_class_balance("Test", y_test)

    print(f"\nCV folds on train ({N_SPLITS}-fold, stratified):")
    for i, (fit_idx, val_idx) in enumerate(get_cv().split(X_train, y_train), start=1):
        n_fit_fraud = int(y_train.iloc[fit_idx].sum())
        n_val_fraud = int(y_train.iloc[val_idx].sum())
        print(f"  Fold {i}: fit rows={len(fit_idx):,} fraud={n_fit_fraud}  |  "
              f"val rows={len(val_idx):,} fraud={n_val_fraud}")

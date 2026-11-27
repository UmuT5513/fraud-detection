"""Shared hyperparameter tuning on the shared CV folds.

tune(model, model_name, variant, param_grid, X_train, y_train)
    Runs GridSearchCV on build_pipeline(model, variant) with the shared folds (get_cv())
    and PR-AUC ("average_precision") as the score. Writes the mean and std PR-AUC of every
    combination to results/tuning/<model>_<variant>.csv (committed) and returns the best
    parameters.

Grid keys are plain model parameter names (e.g. "C"); the "model__" prefix that the
pipeline needs is added automatically.

Optimistic bias: the best parameters are chosen on the same CV folds that report their
score, so the best CV PR-AUC is slightly optimistic (selection bias). State this in the
report; the unbiased check is the single final evaluation on the held-out test set.

Model files can optionally define a grid per spec and variant:

    GRIDS = {"<spec name>": {"<variant>": {"C": [0.1, 1, 10]}}}

and run them with (from the repository root):

    python -m src.tune <module_name>      # e.g. python -m src.tune yunus

Put the best parameters into a fixed ModelSpec afterwards, so run_all.py does not
re-tune on every run. The test set is NOT used here.
"""

import argparse
import importlib
import time

import pandas as pd
from sklearn.model_selection import GridSearchCV

from src.config import N_JOBS, RESULTS_DIR
from src.data import get_cv, get_train_test, load_data
from src.evaluate import _safe_name
from src.models import ModelSpec
from src.pipeline import VARIANTS, build_pipeline

TUNING_DIR = RESULTS_DIR / "tuning"
PREFIX = "model__"


def _prefix_grid(param_grid):
    """Add the 'model__' prefix to every grid key (dict or list of dicts, as in sklearn)."""
    def prefix(grid: dict) -> dict:
        return {k if k.startswith(PREFIX) else PREFIX + k: v for k, v in grid.items()}
    if isinstance(param_grid, dict):
        return prefix(param_grid)
    return [prefix(g) for g in param_grid]


def _strip(params: dict) -> dict:
    """Remove the 'model__' prefix from parameter names."""
    return {k.removeprefix(PREFIX): v for k, v in params.items()}


def tune(model, model_name: str, variant: str, param_grid, X_train, y_train) -> dict:
    """Grid-search model parameters for one variant on the shared CV folds (PR-AUC).

    Returns the best parameters without the 'model__' prefix, e.g. {"C": 0.1, "penalty": "l2"}.
    The best CV score is slightly optimistic, because the same folds select and score it.
    """
    start = time.perf_counter()
    search = GridSearchCV(
        build_pipeline(model, variant), _prefix_grid(param_grid),
        cv=get_cv(), scoring="average_precision", n_jobs=N_JOBS,
        refit=False,  # we only need the best parameters, not a final fitted model
        error_score="raise",
    )
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    res = search.cv_results_
    table = pd.DataFrame([_strip(p) for p in res["params"]])
    table["pr_auc_mean"] = res["mean_test_score"].round(6)
    table["pr_auc_std"] = res["std_test_score"].round(6)
    table["rank"] = res["rank_test_score"]
    # Fit times are not saved: they vary between machines (see results/timings.csv rule).
    table = table.sort_values(["rank", *table.columns[:-3]], kind="stable").reset_index(drop=True)

    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    path = TUNING_DIR / f"{_safe_name(model_name)}_{_safe_name(variant)}.csv"
    table.to_csv(path, index=False)

    best = _strip(search.best_params_)
    i = search.best_index_
    print(f"{model_name} [{variant}]  {len(table)} combination(s), tuning time {elapsed:.1f}s")
    print(f"  best params        {best}")
    print(f"  best PR-AUC        {res['mean_test_score'][i]:.4f} +/- {res['std_test_score'][i]:.4f}"
          f"  (slightly optimistic: selected on the same folds)")
    print(f"  all combinations -> {path.relative_to(RESULTS_DIR.parent)}")
    return best


def _load_grids(module_name: str) -> list[tuple[ModelSpec, str, object]]:
    """Return (spec, variant, grid) jobs from a model module's GRIDS; validate before loading data."""
    module = importlib.import_module(f"src.models.{module_name}")
    grids = getattr(module, "GRIDS", None)
    if not isinstance(grids, dict) or not grids:
        raise SystemExit(f"src/models/{module_name}.py defines no GRIDS = {{spec name: {{variant: grid}}}}.")
    specs = {s.name: s for s in getattr(module, "SPECS", [])}

    jobs = []
    for spec_name, by_variant in grids.items():
        if spec_name not in specs:
            raise ValueError(f"GRIDS spec '{spec_name}' is not in SPECS of src/models/{module_name}.py. "
                             f"Available: {sorted(specs)}")
        for variant, grid in by_variant.items():
            if variant not in VARIANTS:
                raise ValueError(f"Unknown variant '{variant}' for '{spec_name}'. Choose one of {VARIANTS}.")
            build_pipeline(specs[spec_name].model, variant)  # fail fast, e.g. no class_weight
            jobs.append((specs[spec_name], variant, grid))
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grid-search the GRIDS of model modules.")
    parser.add_argument("modules", nargs="+", metavar="MODULE",
                        help="module name(s) in src/models/ (e.g. yunus)")
    args = parser.parse_args(argv)

    start = time.perf_counter()
    jobs = [job for name in args.modules for job in _load_grids(name)]
    X_train, _, y_train, _ = get_train_test(load_data())  # test set stays unused here
    print(f"{len(jobs)} tuning job(s).\n")

    summary = []
    for i, (spec, variant, grid) in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] ", end="")
        summary.append((spec.name, variant, tune(spec.model, spec.name, variant, grid, X_train, y_train)))
        print()

    print("Best parameters:")
    for name, variant, best in summary:
        print(f"  {name} [{variant}]: {best}")
    total = time.perf_counter() - start
    print(f"Total time: {int(total // 60)} min {total % 60:.1f} s")


if __name__ == "__main__":
    main()

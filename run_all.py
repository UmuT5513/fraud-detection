"""Run cross-validation for every model registered in src/models/.

Usage (from the repository root):
    python run_all.py                    # all model modules
    python run_all.py --only baseline    # only src/models/baseline.py (one or more names)

Metrics are upserted into results/cv_results.csv, fit times into results/timings.csv
(one row per model + variant). OOF predictions are written to results/oof/ only for
specs with save_oof=True. The test set is NOT used here; it is reserved for the final
evaluation.
"""

import argparse
import importlib
import pkgutil
import time

import src.models
from src.data import get_train_test, load_data
from src.evaluate import evaluate, save_oof_predictions
from src.models import ModelSpec
from src.pipeline import build_pipeline


def discover_specs(only: list[str] | None = None) -> list[ModelSpec]:
    """Import model modules in src/models/ and merge their SPECS lists."""
    available = sorted(
        m.name for m in pkgutil.iter_modules(src.models.__path__) if not m.name.startswith("_")
    )
    if only:
        unknown = sorted(set(only) - set(available))
        if unknown:
            raise ValueError(f"Unknown model module(s) {unknown}. Available: {available}")
        selected = [name for name in available if name in only]
    else:
        selected = available

    specs, owner = [], {}
    for module_name in selected:
        module = importlib.import_module(f"src.models.{module_name}")
        module_specs = getattr(module, "SPECS", None)
        if not isinstance(module_specs, list) or not all(isinstance(s, ModelSpec) for s in module_specs):
            raise TypeError(f"src/models/{module_name}.py must define SPECS = [ModelSpec(...), ...]")
        for spec in module_specs:
            if spec.name in owner:
                raise ValueError(
                    f"Duplicate ModelSpec name '{spec.name}' in src/models/{owner[spec.name]}.py "
                    f"and src/models/{module_name}.py. Names must be unique."
                )
            owner[spec.name] = module_name
            specs.append(spec)

    print(f"Model modules: {selected} -> {len(specs)} spec(s)")
    return specs


def run(specs: list[ModelSpec]) -> None:
    """Evaluate every spec/variant on the shared CV folds."""
    start = time.perf_counter()

    # Build every pipeline first, so a wrong variant fails in seconds, not mid-run.
    jobs = [(spec, variant, build_pipeline(spec.model, variant))
            for spec in specs for variant in spec.variants]

    df = load_data()
    X_train, _, y_train, _ = get_train_test(df)  # test set stays unused here
    print(f"Loaded data in {time.perf_counter() - start:.1f}s; {len(jobs)} model/variant job(s).\n")

    for i, (spec, variant, pipeline) in enumerate(jobs, start=1):
        job_start = time.perf_counter()
        print(f"[{i}/{len(jobs)}] ", end="")
        evaluate(pipeline, spec.name, variant, X_train, y_train)
        if spec.save_oof:
            save_oof_predictions(pipeline, spec.name, variant, X_train, y_train)
        print(f"  job time {time.perf_counter() - job_start:.1f}s\n")

    total = time.perf_counter() - start
    print(f"Total time: {int(total // 60)} min {total % 60:.1f} s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cross-validate all registered models.")
    parser.add_argument("--only", nargs="+", metavar="MODULE",
                        help="run only these modules from src/models/ (e.g. --only baseline)")
    args = parser.parse_args(argv)
    run(discover_specs(args.only))


if __name__ == "__main__":
    main()

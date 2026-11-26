"""Model registry.

Each team member defines their models in their own file, src/models/<name>.py, as:

    SPECS = [ModelSpec(...), ...]

run_all.py discovers every module in this package automatically (files starting
with "_" are skipped, so they can hold shared helpers).
"""

from dataclasses import dataclass, field


@dataclass
class ModelSpec:
    name: str                       # unique name used in cv_results.csv and OOF file names
    model: object                   # unfitted scikit-learn classifier
    variants: list = field(default_factory=lambda: ["none"])
    save_oof: bool = False          # True -> also save OOF predictions (doubles the run time)

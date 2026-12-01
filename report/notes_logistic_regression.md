# Logistic Regression: results and notes

Model file: `src/models/yunus.py`. Base model: `LogisticRegression(max_iter=1000, solver="liblinear")`.
All numbers are 5-fold stratified CV on the train set (40,000 rows, 74 frauds, 14–15 frauds per
validation fold), `SEED = 5009`, taken from `results/cv_results.csv`. The test set was not used.
Recall, precision and F1 are at the default 0.5 threshold.

## Default vs tuned

Tuning: `python -m src.tune yunus`, grid search on the same CV folds with PR-AUC as the score.
Grid: `C` in {0.001, 0.01, 0.1, 1, 10} × `penalty` in {l1, l2}. C=10 was dropped for
`class_weight` (see below). The two variants with the best default PR-AUC were tuned: `none`
(0.751) and `class_weight` (0.676); `smote` (0.672) was a very close third. All combinations are
in `results/tuning/LogisticRegression_<variant>.csv`.

| Model | Variant | Parameters | PR-AUC (mean ± std) | Recall | Precision | F1 | ROC-AUC |
|-------|---------|------------|---------------------|--------|-----------|----|---------|
| LogisticRegression | none | C=1, l2 (default) | 0.751 ± 0.042 | 0.582 | 0.855 | 0.685 | 0.977 |
| LogisticRegression_tuned_none | none | C=0.1, l1 | 0.769 ± 0.038 | 0.569 | 0.889 | 0.680 | 0.976 |
| LogisticRegression | class_weight | C=1, l2 (default) | 0.676 ± 0.086 | 0.865 | 0.071 | 0.130 | 0.953 |
| LogisticRegression_tuned_class_weight | class_weight | C=0.01, l2 | 0.708 ± 0.066 | 0.878 | 0.084 | 0.154 | 0.970 |
| LogisticRegression | smote | C=1, l2 (default) | 0.672 ± 0.087 | 0.851 | 0.073 | 0.134 | 0.952 |
| LogisticRegression | undersample | C=1, l2 (default) | 0.397 ± 0.224 | 0.880 | 0.034 | 0.064 | 0.964 |

**Did tuning help?** PR-AUC rose in both variants, but the gains are smaller than one standard
deviation: +0.018 for `none` (std ≈ 0.04) and +0.032 for `class_weight` (std 0.066–0.086).
For `class_weight` the std also fell and ROC-AUC rose from 0.953 to 0.970. The default
(C=1, l2) is inside the grid and the parameters were selected on the same folds that score them,
so "tuned ≥ default" is expected and the tuned CV scores are slightly optimistic (selection
bias). Conclusion: a small improvement that is not clearly larger than fold-to-fold noise.
Stronger regularisation (smaller C) helped in both variants; the best `none` model uses an
L1 penalty, which sets some coefficients to zero.

**Run times** (16-core laptop, `n_jobs=-1`; fit times from `results/timings.csv`):

| Step | Time |
|------|------|
| 4 default variants (`run_all.py --only yunus`) | 20.0 s in total; slowest `smote` with 9.8 s total fit time, fastest `undersample` with 0.2 s |
| Tuning, `none` (10 combinations × 5 folds) | 19.4 s |
| Tuning, `class_weight` without C=10 (8 combinations × 5 folds) | 47.8 s |
| Tuning, `class_weight` with C=10 (first attempt) | stopped after ≈ 11 min, not finished |
| Default + tuned specs (6 jobs) | 17.7 s in total |

## Things that did not work

- **Tuning `class_weight` with C=10 was too slow.** With `class_weight="balanced"` and
  `solver="liblinear"`, the full grid had not finished after about 11 minutes and was stopped.
  Without C=10 the same variant took 48 s, and the `none` grid, C=10 included, took 19 s.
  Likely cause: balanced weights give each fraud about 270 times the weight of a normal
  transaction, and with weak regularisation (large C) liblinear converges very slowly. We did not
  measure whether the L1 or the L2 fit at C=10 was the slow one.
- **Random undersampling was the weakest and least stable variant:** PR-AUC 0.397 ± 0.224.
  Each training fold keeps only about 59 frauds and 59 normal transactions, so most of the
  information about normal transactions is discarded. Its ROC-AUC (0.964) is still high, so the
  overall ranking is reasonable, but precision among the top-ranked transactions is poor.
- **Rebalancing did not improve PR-AUC.** `class_weight` (0.676) and `smote` (0.672) were both
  below `none` (0.751). At the default 0.5 threshold they raise recall to about 0.86 but drop
  precision to about 0.07 (F1 ≈ 0.13). After rebalancing, the 0.5 threshold no longer fits the
  real fraud rate, so a threshold / cost analysis is needed before reading recall and F1.
- **SMOTE gave nothing over class weights:** same PR-AUC as `class_weight` (0.672 vs 0.676)
  at about 1.7 times the fit time (9.8 s vs 5.8 s for 5 folds).
- **Too much L1 regularisation removes the model:** C=0.001 with L1 sets every coefficient to
  zero, so the model predicts a constant and its PR-AUC (0.00185) equals the Dummy baseline.

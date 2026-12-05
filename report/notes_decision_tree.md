# Decision Tree: results and notes

Model file: `src/models/mehmet.py`. Base model: `DecisionTreeClassifier()` (CART). The spec is
named `DecisionTree_mehmet` because `src/models/betul.py` also has a `DecisionTree` spec and spec
names must be unique. All numbers are PR-AUC from 5-fold stratified CV on the train set
(40,000 rows, 74 frauds, 14–15 frauds per validation fold), `SEED = 5009`, taken from the tuning
files `results/tuning/DecisionTree_mehmet_<variant>.csv`. The test set was not used.

## Default vs tuned

Tuning: `python -m src.tune mehmet`, grid search on the shared CV folds with PR-AUC as the score.
Grid: `criterion` in {gini, entropy} × `max_depth` in {3, 5, 8, 12, None} ×
`min_samples_leaf` in {1, 5, 20, 50}. For `smote` the `min_samples_leaf` values 100 and 200 were
added in a second run (see below). `undersample` was not tuned: only about 120 training rows
remain per fold, so the scores are too noisy to choose parameters.

The default tree (gini, no depth limit, `min_samples_leaf=1`) is one point of the grid, so its
score comes from the same files.

| Model | Variant | Parameters | PR-AUC (mean ± std) |
|-------|---------|------------|---------------------|
| DecisionTree_mehmet | none | gini, max_depth=None, min_samples_leaf=1 (default) | 0.463 ± 0.068 |
| DecisionTree_mehmet_tuned_none | none | entropy, max_depth=5, min_samples_leaf=5 | 0.724 ± 0.082 |
| DecisionTree_mehmet | class_weight | gini, max_depth=None, min_samples_leaf=1 (default) | 0.513 ± 0.043 |
| DecisionTree_mehmet_tuned_class_weight | class_weight | entropy, max_depth=8, min_samples_leaf=5 | 0.708 ± 0.032 |
| DecisionTree_mehmet | smote | gini, max_depth=None, min_samples_leaf=1 (default) | 0.213 ± 0.063 |
| DecisionTree_mehmet_tuned_smote | smote | entropy, max_depth=5, min_samples_leaf=200 | 0.662 ± 0.067 |

TODO: recall, precision, F1 and ROC-AUC of these specs, from `python run_all.py --only mehmet`
(`results/cv_results.csv`).

**Did tuning help?** Yes, clearly, unlike for Logistic Regression. The gains are +0.26 (`none`),
+0.20 (`class_weight`) and +0.45 (`smote`), several times larger than the standard deviations
(0.03–0.08). The tuned scores are still slightly optimistic, because the parameters were chosen on
the same folds that score them (selection bias), but this bias cannot explain gains of this size.

**Why the default tree is weak.** A fully grown tree keeps splitting until almost every leaf is
pure, so it learns the ~60 frauds of each training fold one by one (overfitting). Its
`predict_proba` is the fraud rate inside the leaf; with pure leaves the scores are almost only 0
or 1, so the ranking that PR-AUC needs is very coarse. Larger leaves (`min_samples_leaf` ≥ 5) and
a depth limit give more distinct probability values and generalise better. In the `none` variant,
the default tree ranks 39th of 40 combinations, and every combination with `min_samples_leaf=1`
is below 0.70.

**Other observations**

- **Entropy was better than gini** for the best model in all three variants
  (`none`: 0.724 vs 0.635, `class_weight`: 0.708 vs 0.700, `smote`: 0.662 vs 0.660). The
  difference is large only in `none`.
- **Leaf size mattered more than depth.** In `none`, the best score for each `max_depth` stays
  between 0.70 and 0.73, while the best score for each `min_samples_leaf` ranges from 0.64
  (`min_samples_leaf=50`) to 0.72 (`min_samples_leaf=5`).
- **`class_weight` was the most stable** tuned variant (std 0.032 vs 0.082 for `none`), with a
  slightly lower mean.

**Run times** (our laptop, `n_jobs=-1`; tuning times printed by `src.tune`):

| Step | Time |
|------|------|
| Tuning, `none` (40 combinations × 5 folds) | 40–46 s |
| Tuning, `class_weight` (40 combinations × 5 folds) | 30–31 s |
| Tuning, `smote`, first grid (40 combinations × 5 folds) | 102 s |
| Tuning, `smote`, extended grid (60 combinations × 5 folds) | 145 s |

## Things that did not work

- **SMOTE did not help the tree.** The fully grown tree with SMOTE has the lowest score of all
  three grids (0.213 ± 0.063): it fits the synthetic frauds exactly. Even tuned, `smote` (0.662) stays
  below `none` (0.724), and its fit time is the highest because SMOTE doubles the training rows.
- **The best SMOTE leaf size is at the edge of the grid.** In the first run the best
  `min_samples_leaf` was 50, the largest value tried (0.625). After adding 100 and 200, the best
  was 200 (0.662), again the largest value. The optimum may be even larger; this was not tested.
- **Class weights alone did not beat no imbalance handling** (0.708 vs 0.724), but the difference
  is inside one standard deviation.

## Comparison with the other models (CV PR-AUC, train set)

| Model | Variant | PR-AUC (mean ± std) |
|-------|---------|---------------------|
| LogisticRegression_tuned_none | none | 0.769 ± 0.038 |
| GaussianNB_tuned | smote | 0.740 ± 0.060 |
| DecisionTree_mehmet_tuned_none | none | 0.724 ± 0.082 |
| IsolationForest_normal_only_tuned | none | 0.415 ± 0.077 |

The tuned tree is close to Logistic Regression and Naive Bayes; the differences are smaller than
the standard deviations, so these three models cannot be separated with CV alone. The tree's
advantage is that its rules can be read and explained directly.

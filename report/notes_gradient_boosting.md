# Gradient Boosting: results and notes (Betul)

Model file: `src/models/betul.py`. Model: `HistGradientBoostingClassifier` with the 4 imbalance
variants, plus one tuned spec. All numbers are 5-fold stratified CV on the train set (40,000 rows,
74 frauds, 14–15 frauds per validation fold), `SEED = 5009`, from `results/cv_results.csv`.
The test set was not used. Recall, precision and F1 are at the default 0.5 threshold.

## Method and why it was chosen

Gradient boosting builds shallow decision trees one after another. Every new tree is fitted to the
errors (the gradients of the log-loss) of the trees before it, and the outputs of all trees are
added up, scaled by the learning rate. Bagging (Random Forest) averages independent trees to reduce
variance; boosting adds dependent trees to reduce bias.

`HistGradientBoostingClassifier` is scikit-learn's histogram-based version (LightGBM-style): every
feature is binned into at most 255 bins before training. We chose it instead of
`GradientBoostingClassifier` because it is much faster on 40k rows (about 80k after SMOTE), the
full run takes seconds, and it supports `class_weight`, so all 4 variants can be compared.
Gradient boosting is one of the four models required for Topic 1.

## Default parameters, all variants

| Variant | PR-AUC (mean ± std) | Recall | Precision | F1 | ROC-AUC |
|---------|---------------------|--------|-----------|----|---------|
| none | 0.293 ± 0.132 | 0.448 | 0.453 | 0.422 | 0.582 |
| class_weight | 0.739 ± 0.075 | 0.811 | 0.700 | 0.747 | 0.942 |
| smote | **0.808 ± 0.055** | 0.851 | 0.775 | 0.809 | 0.979 |
| undersample | 0.523 ± 0.126 | 0.920 | 0.044 | 0.083 | 0.957 |

- Imbalance handling is essential for this model: PR-AUC goes from 0.293 (none) to 0.808 (smote).
- `undersample` has the highest recall (0.92) but precision 0.044: about 22 false alarms for every
  fraud caught.
- Default HGB + smote (0.808) is already above the tuned LogisticRegression (0.769 ± 0.038) and the
  tuned GaussianNB (0.740 ± 0.060).

## Hyperparameter tuning

`python -m src.tune betul`, grid search on the same CV folds with PR-AUC as the score. Only `smote`,
the best default variant, was tuned. Grid (24 combinations): `learning_rate` {0.03, 0.1, 0.3} ×
`max_iter` {100, 300} × `max_leaf_nodes` {15, 31} × `l2_regularization` {0, 1}. All combinations
are in `results/tuning/HistGradientBoosting_smote.csv`.

Best: `learning_rate=0.3, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0`
(spec `HistGradientBoosting_tuned_smote`).

| Model | Variant | PR-AUC (mean ± std) | Recall | Precision | F1 | ROC-AUC |
|-------|---------|---------------------|--------|-----------|----|---------|
| HistGradientBoosting (default) | smote | 0.808 ± 0.055 | 0.851 | 0.775 | 0.809 | 0.979 |
| HistGradientBoosting_tuned_smote | smote | **0.820 ± 0.029** | 0.838 | 0.758 | 0.795 | 0.967 |

Interpretation: the mean gain (+0.012) is much smaller than the std (0.055), so we cannot say the
tuned model ranks frauds better. What changed is stability: the std almost halved (0.055 → 0.029),
i.e. the result depends less on which 14–15 frauds are in the validation fold. Smaller trees
(15 leaves) with L2 regularization fit the few frauds less tightly. The best value of
`learning_rate` (0.3) is at the edge of the grid, so a larger value could still be tried.
Selection bias: the parameters were chosen on the same folds that score them, so 0.820 is slightly
optimistic; only the final test-set evaluation is unbiased.

## Ablation (`notebooks/betul_ablation.py`, `results/betul_ablation.csv`)

Starting from the full pipeline of the best default model (RobustScaler on Time/Amount → SMOTE →
HGB), one step is removed at a time, on the same folds.

| Experiment | PR-AUC (mean ± std) | Change |
|------------|---------------------|--------|
| full (scaler + SMOTE) | 0.808 ± 0.055 | 0 |
| without scaler | 0.807 ± 0.058 | −0.001 |
| without SMOTE | 0.293 ± 0.132 | −0.515 |
| without SMOTE, early_stopping=False | 0.322 ± 0.224 | −0.486 |
| without Time feature | 0.817 ± 0.056 | +0.009 |
| without Amount feature | 0.781 ± 0.067 | −0.027 |
| class_weight instead of SMOTE | 0.739 ± 0.075 | −0.069 |
| class_weight, early_stopping=False | 0.782 ± 0.061 | −0.026 |

- **SMOTE is the step that matters:** removing it costs 0.515 PR-AUC.
- **Scaling has no effect:** trees split on thresholds of single features, so a monotone scaling
  does not change the splits. The tiny difference comes only from SMOTE, which uses distances
  between neighbours to create new frauds, and those distances depend on the scale of Time/Amount.
- **Time and Amount:** removing Time slightly improves the score and removing Amount slightly
  lowers it, but both changes are inside one std, so neither is a meaningful effect.
- **Early stopping:** HGB switches on early stopping automatically for more than 10,000 rows and
  keeps 10% of the fold (about 6 frauds) as its validation set. Turning it off helps the
  `class_weight` model (0.739 → 0.782) but does not rescue the unweighted model (0.293 → 0.322,
  with an even larger std).

## Things that did not work (for the report)

1. **Gradient boosting without imbalance handling, and our fix for it.** Why we tried it:
   boosting is often strong on imbalanced data without changes. Result: PR-AUC 0.293 ± 0.132 and
   ROC-AUC 0.58, close to random ranking in some folds. Our hypothesis was that the automatic early
   stopping, with only ~6 frauds in its internal validation set, stops training too early. Turning
   early stopping off did not fix it (0.322 ± 0.224). So the problem is the imbalance itself: with
   0.18% frauds, the log-loss is dominated by normal transactions. Only SMOTE or class weights
   fixed it.
2. **Random undersampling.** Why we tried it: the simplest and fastest way to balance the classes.
   Result: highest recall (0.920) but precision 0.044 and F1 0.083. Each fold keeps only about 59
   normal transactions, so the model never learns what most normal transactions look like and
   flags many of them.
3. (Optional) **Tuning gave almost no gain in the mean** (+0.012, inside the std); its benefit was
   a lower std.

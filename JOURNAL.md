# Group Journal

One entry per week, newest at the bottom. Each entry has 3–5 sentences covering what we
tried, what happened, what comes next and who did it. Take numbers from
`results/cv_results.csv` and report PR-AUC as mean ± std.

## Entry template

```markdown
## Week N: YYYY-MM-DD – MM-DD

Tried: ... Happened: ... Next: ... Who: ...
```

## Week 1: 2026-11-23 – 11-29

We set up the shared infrastructure: a fixed `SEED = 5009`, a 50,000-row sample, an 80/20
stratified train/test split, 5-fold stratified CV, a preprocessing + imbalance pipeline
(none / class_weight / smote / undersample), CV evaluation with OOF export and the
`src/models/` model registry. The DummyClassifier (prior) baseline scores PR-AUC
0.0019 ± 0.0001 and ROC-AUC 0.50, which every model must beat. With only 74 frauds in the
train set (14–15 per validation fold), metric standard deviations will be high. Next, each
member adds their own models in `src/models/<name>.py`. Who: Yunus (shared infrastructure).

Umut tried GaussianNB and IsolationForest (unsupervised anomaly detection, the topic's extra
challenge) with the imbalance variants, grid-searched both on PR-AUC and chose the decision
threshold by cost (missed fraud = `Amount`, false alarm = `FP_COST` = 5) on the OOF predictions.
Tuned GaussianNB (`var_smoothing` = 100, smote) reached PR-AUC 0.740 ± 0.060 against
0.102 ± 0.009 untuned; the best IsolationForest (trained on normal transactions only) reached
0.415 ± 0.077. The cost-optimal threshold cut the cost of flagging nothing by 74 % for
GaussianNB and by 45 % for IsolationForest, and the default 0.5 threshold was far from optimal
for every model. Next: compare with the other members' supervised models and apply the chosen
thresholds once on the test set. Who: Umut (`src/models/umut.py`,
`notebooks/umut_cost_threshold.ipynb`).

## Week 2: 2026-11-30 – 12-06

Yunus added Logistic Regression with the four imbalance variants and grid-searched `C` and
`penalty` with the new shared tuning helper (`src/tune.py`); Ömer added the EDA notebook and
first Decision Tree, Random Forest and Gradient Boosting experiments with SMOTE. Tuned Logistic
Regression (C = 0.1, L1, no resampling) reached CV PR-AUC 0.769 ± 0.038, the best so far, but
its gain over the default model (0.751 ± 0.042) is within one standard deviation, and random
undersampling was the weakest and least stable variant (0.397 ± 0.224). The full `run_all.py`
pipeline (21 model/variant jobs) finishes in under one minute. Next: move the tree models into
`src/models/` so every model is compared on the same CV folds with PR-AUC, select the final
model, choose its threshold by cost on the OOF predictions and evaluate it once on the test
set. Who: Yunus (`src/models/yunus.py`, `src/tune.py`), Ömer (`notebooks/omer.ipynb`).

Mehmet moved the Decision Tree into `src/models/mehmet.py` with the four imbalance variants and
grid-searched `criterion`, `max_depth` and `min_samples_leaf` on PR-AUC; for `smote` the leaf
grid was extended to 200 because the best value was at the edge of the first grid. The default,
fully grown tree overfits (PR-AUC 0.463 ± 0.068 without resampling, 0.213 ± 0.063 with SMOTE),
while the tuned tree (entropy, depth 5, at least 5 rows per leaf, no resampling) reached
0.724 ± 0.082, close to Logistic Regression and Naive Bayes, and the best F1 at the 0.5 threshold
in `results/cv_results.csv` (0.776). SMOTE and undersampling did not help the tree. Next: include the tree in the final
model comparison and the cost / threshold analysis. Who: Mehmet (`src/models/mehmet.py`,
`report/notes_decision_tree.md`).

Ömer did the EDA (class balance, Amount/Time distributions, correlations, boxplots), a
LazyPredict scan of 26 classifiers and Decision Tree, Random Forest, Logistic Regression and
Gradient Boosting (sklearn) with SMOTE in `notebooks/omer.ipynb`. On the shared CV folds Random
Forest was the strongest of these (PR-AUC 0.774 ± 0.058 with SMOTE, 0.801 ± 0.024 without
imbalance handling); an ablation showed that neither SMOTE nor class weights improve RF or
Logistic Regression. Also tried: GridSearchCV for RF and GB (scored on F1), KNN and random
undersampling (both failed), Isolation Forest, and a time-based split, which gave higher, not
lower, test PR-AUC than the random split (only 18 test frauds, so the difference is uncertain).
Next: move the notebook models into `src/models/omer.py`, final model selection, report.
Who: Ömer (`notebooks/omer.ipynb`, `results/omer_*.csv`, `report/figures/omer_*.png`).

Betül added HistGradientBoosting in `src/models/betul.py` with the four imbalance variants and
tuned the smote variant (learning rate, iterations, leaves, L2) on PR-AUC. Default HGB + SMOTE
reached 0.808 ± 0.055 and the tuned model 0.820 ± 0.029, the best mean CV score of the team
(tuning also cut the std from 0.055 to 0.029); without imbalance handling it collapsed to 0.293 ± 0.132. Her ablation
(`notebooks/betul_ablation.py`) showed that SMOTE is the step that matters (−0.515 without it),
scaling has no effect, and turning off the automatic early stopping does not rescue the
unweighted model. Who: Betül (`src/models/betul.py`, `report/notes_gradient_boosting.md`).

## Week 3: 2026-12-06

Ömer moved Random Forest and Gradient Boosting into `src/models/omer.py` and ran the full
`run_all.py` (41 model/variant jobs, about 5–7 minutes), so every model is now in
`results/cv_results.csv`. Random Forest scored 0.801 ± 0.024 without imbalance handling and
0.676 ± 0.055 with undersampling; classic Gradient Boosting improved with SMOTE (0.622 → 0.712),
like HGB. The report was written from all members' results. Who: Ömer, whole team (report).

## Final model selection

**HistGradientBoosting_tuned_smote** (Betül), chosen on CV before the test set was used: the
highest mean PR-AUC (0.820 ± 0.029; the lowest std belongs to RF); Random Forest (0.801 ± 0.024) and tuned
Logistic Regression (0.769 ± 0.038) are within one std. Single evaluation on the held-out test set
(10,000 rows, 18 frauds, threshold 0.5): PR-AUC 0.738, ROC-AUC 0.960, precision 0.93, recall
0.72 (13 TP, 1 FP, 5 FN), F1 0.81, cost 288 against 2,765 for flagging nothing (−90 %). The best
model of every member was also scored once on the test set for comparison
(`results/final_test_results.csv`).

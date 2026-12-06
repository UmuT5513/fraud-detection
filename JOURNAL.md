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

<<<<<<< HEAD
## Week 2: 2026-11-30 – 12-02

Ömer started with exploratory data analysis on the 50,000-row sample: class distribution (49,908 normal
vs 92 fraud, 0.184 %), Amount and Time distributions, correlation bar chart, heatmap and boxplots for
V1-V28. Applied RobustScaler to Time and Amount (V1-V28 already PCA-scaled). Ran a LazyPredict scan
across 26 classifiers to shortlist candidates, then trained Decision Tree, Random Forest, Logistic
Regression and Gradient Boosting with SMOTE inside an imblearn Pipeline. 5-fold stratified CV results
(PR-AUC mean ± std): DT 0.437 ± 0.058, RF 0.816 ± 0.033, LR 0.131 ± 0.015, GB 0.562 ± 0.014. Random
Forest is the clear leader. Plotted Precision-Recall curves for all four models. Next: hyperparameter
tuning, failed-experiment documentation, research questions. Who: Ömer (`notebooks/omer.ipynb`).

## Week 3: 2026-12-03 – 12-06

Ömer ran GridSearchCV for Random Forest and Gradient Boosting with SMOTE in the pipeline. Best RF
(max_depth=None, min_samples_split=5, n_estimators=100) reached CV F1 0.829; best GB (learning_rate=0.2,
max_depth=7, n_estimators=200) reached CV F1 0.788. Documented two failed approaches: KNN (CV F1 0.403,
extremely slow on 50 k rows) and random undersampling (training set collapsed to 148 rows, poor
generalisation). Added confusion matrices for all models. For Research Q3 (time-based vs random split),
sorted by Time and used the first 80 % as train, last 20 % as test: RF PR-AUC improved from 0.74
(random) to 0.83 (time-based), and GB from 0.74 to 0.83, suggesting the temporal structure helps rather
than hurts. Plotted feature-importance bar charts for RF and GB (V14, V17, V12 most important). Started
report preparation. Next: finish report, slides, final model selection, Isolation Forest / class_weight
experiments. Who: Ömer (`notebooks/omer.ipynb`, `results/`).
=======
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
>>>>>>> origin/main

## Final model selection

TODO: which model + variant was chosen, why, and its single evaluation on the held-out test set.

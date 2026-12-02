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
member adds their own models in `src/models/<name>.py`. Who: TODO.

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

## Final model selection

TODO: which model + variant was chosen, why, and its single evaluation on the held-out test set.

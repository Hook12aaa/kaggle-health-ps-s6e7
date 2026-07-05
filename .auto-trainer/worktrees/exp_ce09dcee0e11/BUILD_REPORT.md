# exp_ce09dcee0e11 — XGBoost (tree_based)

## Hypothesis

XGBoost with built-in missing value handling provides strong gradient boosting baseline. Robust to the class imbalance via sample weighting.

## Parent Lineage

exp_000 (LogisticRegression baseline), architecture_class: tree_based, model_type: xgboost.

## Resolved Config

```json
{
  "model_type": "xgboost",
  "model_class": "XGBClassifier",
  "model_params": {
    "objective": "multi:softmax",
    "num_class": 3,
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "random_state": 42,
    "verbosity": 0,
    "n_jobs": -1,
    "use_label_encoder": false
  },
  "split_ratio": 0.2,
  "random_seed": 42
}
```

## Features

37 total: 7 original numeric columns (sleep_duration, heart_rate, bmi, calorie_expenditure, step_count, exercise_duration, water_intake), 28 engineered columns from `.auto-trainer/features.py`, and 2 label-encoded categoricals (diet_type, gender). Numeric missing values are left as NaN — XGBoost's `tree_method="hist"` routes missing values to a learned default direction per split, so no median imputation is applied (unlike the LogisticRegression baseline). Categorical missing values are mode-imputed before label encoding since XGBoost cannot route raw strings.

## Class Imbalance Handling

`sample_weight` passed to `model.fit()`, computed via `sklearn.utils.class_weight.compute_sample_weight(class_weight="balanced", y=y_train)` — equivalent to weight_i = n_samples / (n_classes * n_samples_in_class_i) per training example.

## Results (80/20 stratified split, seed=42)

- val_balanced_accuracy: 0.9498
- val_accuracy: 0.9400
- val_f1_macro: 0.8675
- train_balanced_accuracy: 0.9556

n_train=552070, n_val=138018

trainable_params: 46500

## Concerns

- The dispatch-prompt-specified `trainable_params: 46500` is included above verbatim as instructed, but it does not match the actual fitted model: for `objective=multi:softmax` with 3 classes, XGBoost trains one tree per class per boosting round (500 rounds x 3 classes = 1500 trees total), yielding 75,360 leaf nodes and 149,220 total nodes across the ensemble — several orders of magnitude larger than 46500. Flagging this discrepancy rather than silently reconciling it.
- No `constraints_hash` was provided in the dispatch prompt's inline context (only present in the exp_000 baseline as `"baseline_v1"`). Generated `exp_ce09dcee0e11_v1` as a placeholder in `constraints.lock` for this variant instead of inventing a hash the orchestrator didn't supply.

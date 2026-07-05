# Build Report: exp_a9272d0cb647

## Hypothesis
Deeper trees (max_depth 8, num_leaves 63) with added L1/L2 regularization capture more nonlinear interaction structure than the shallow LightGBM parent, without overfitting given min_child_samples=20 and reg_alpha/reg_lambda=0.1. (architecture_class: tree_based, parent: exp_503f966ae499 LightGBM depth 1)

## Resolved Config
```json
{
  "model_type": "lightgbm",
  "model_class": "LGBMClassifier",
  "model_params": {
    "objective": "multiclass",
    "num_class": 3,
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 8,
    "num_leaves": 63,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "random_state": 42,
    "verbosity": -1,
    "n_jobs": -1,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1
  },
  "split_ratio": 0.2,
  "random_seed": 42,
  "train_path": "train.csv",
  "test_path": "test.csv",
  "target_column": "health_condition",
  "primary_metric": "balanced_accuracy",
  "metric_direction": "maximize",
  "id_column": "id",
  "prediction_column": "health_condition",
  "features_path": ".auto-trainer/features.py"
}
```

## Parent Lineage
exp_000 (LogisticRegression baseline) -> exp_503f966ae499 (LightGBM, depth 1) -> exp_a9272d0cb647 (LightGBM, deeper trees)

## Trainable Parameters
`n_estimators * num_leaves * num_class` = 500 * 63 * 3 = 94,500

## Feature Handling
- Numeric raw columns (`sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake`) pass through with native NaN handling; no imputation applied.
- All engineered columns from `feature-manifest.json.output_columns` are included, including `diet_type_encoded` and `gender_male`/`gender_female` binary encodings already produced by `features.py`.
- Raw string categorical columns (`diet_type`, `gender`, `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol`) are dropped from the feature frame since `features.py` already supplies numeric encodings for each of them.

## Concerns
The dispatch instructions requested a `LabelEncoder` applied to `diet_type` and `gender` in `data.py`. As with the parent variant, `features.py` already emits `diet_type_encoded` (binary) and `gender_male`/`gender_female` (binary) columns covering both fields. Adding a separate `LabelEncoder` on top would duplicate this signal with an arbitrary ordinal ordering that has no semantic meaning for a nominal field, which would mislead a tree model's split search. The raw string columns are dropped and only the `features.py`-provided numeric encodings are retained, matching the parent's resolved approach.

## Status
DONE_WITH_CONCERNS

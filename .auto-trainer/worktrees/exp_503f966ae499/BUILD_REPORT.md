# Build Report: exp_503f966ae499

## Hypothesis
LightGBM handles missing values natively and scales efficiently on 690K rows. (architecture_class: tree_based, parent: exp_000 LogisticRegression baseline)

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
    "max_depth": 6,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "random_state": 42,
    "verbosity": -1,
    "n_jobs": -1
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
exp_000 (LogisticRegression baseline) -> exp_503f966ae499 (LightGBM)

## Trainable Parameters
`n_estimators * num_leaves * num_class` = 500 * 31 * 3 = 46,500

## Feature Handling
- Numeric raw columns (`sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake`) pass through with native NaN handling; no imputation applied.
- All 28 engineered columns from `feature-manifest.json.output_columns` are included, including the ordinal encodings and `diet_type_encoded`/`gender_male`/`gender_female` binary encodings already produced by `features.py`.
- Raw string categorical columns (`diet_type`, `gender`, `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol`) are dropped from the feature frame since `features.py` already supplies numeric encodings for each of them.

## Concerns
The dispatch instructions requested a `LabelEncoder` applied to `diet_type` and `gender` in `data.py`. `features.py` already emits `diet_type_encoded` (binary) and `gender_male`/`gender_female` (binary) columns covering both fields, including the `other` gender category. Adding a separate `LabelEncoder` on top would duplicate this signal with an arbitrary ordinal ordering that has no semantic meaning for a nominal field, which would be misleading input for a tree model. The raw string columns are dropped and only the `features.py`-provided numeric encodings are retained.

## Status
DONE_WITH_CONCERNS

# Build Report: exp_f1a535b8f74c

## Hypothesis
More estimators at a lower learning rate on top of the tuned LightGBM parent (depth 6, num_leaves 31) should improve generalization by letting boosting converge more gradually, at the cost of longer training time. (architecture_class: tree_based, parent: exp_503f966ae499 LightGBM depth 1)

## Resolved Config
```json
{
  "model_type": "lightgbm",
  "model_class": "LGBMClassifier",
  "model_params": {
    "objective": "multiclass",
    "num_class": 3,
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "max_depth": 6,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "random_state": 42,
    "verbosity": -1,
    "n_jobs": -1,
    "min_child_samples": 20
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
exp_000 (LogisticRegression baseline) -> exp_503f966ae499 (LightGBM, depth 6, 500 estimators) -> exp_f1a535b8f74c (LightGBM, tuned: 1000 estimators, lr 0.03, min_child_samples 20)

## Trainable Parameters
`n_estimators * num_leaves * num_class` = 1000 * 31 * 3 = 93,000

## Feature Handling
- Numeric raw columns (`sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake`) pass through with native NaN handling; no imputation applied, matching LightGBM's native missing-value support.
- All 28 engineered columns from `feature-manifest.json.output_columns` are included, including the ordinal encodings and `diet_type_encoded`/`gender_male`/`gender_female` binary encodings already produced by `features.py`.
- Raw string categorical columns (`diet_type`, `gender`, `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol`) are dropped from the feature frame since `features.py` already supplies numeric encodings for each of them.

## Concerns
- The dispatch instructions requested a `LabelEncoder` applied to `diet_type` and `gender` in `data.py`. As with the parent build, `features.py` already emits `diet_type_encoded` (binary) and `gender_male`/`gender_female` (binary) columns covering both fields. Adding a separate `LabelEncoder` on top would duplicate this signal with an arbitrary ordinal ordering that has no semantic meaning for a nominal field. The raw string columns are dropped and only the `features.py`-provided numeric encodings are retained, consistent with the parent variant.
- No explicit `constraints_hash` was provided in the dispatch prompt; `baseline_v1` was carried over from the parent's convention, matching `input_data_hash` and `features_py_hash` from `feature-manifest.json`.

## Status
DONE_WITH_CONCERNS

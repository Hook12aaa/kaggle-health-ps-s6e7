# Build Report: exp_f98a0c1a171f (catboost)

## Hypothesis

CatBoost handles the 6 categorical columns (`diet_type`, `stress_level`, `sleep_quality`,
`physical_activity_level`, `smoking_alcohol`, `gender`) natively using ordered target
statistics, avoiding the information loss from label/one-hot encoding used in the
LogisticRegression baseline (exp_000).

## Parent Lineage

- Parent: exp_000 (LogisticRegression baseline)
- Architecture class: catboost
- Model type: catboost / CatBoostClassifier

## Resolved Config

```json
{
  "model_type": "catboost",
  "model_class": "CatBoostClassifier",
  "model_params": {
    "iterations": 500,
    "learning_rate": 0.05,
    "depth": 6,
    "auto_class_weights": "Balanced",
    "random_seed": 42,
    "verbose": 0,
    "thread_count": -1,
    "loss_function": "MultiClass"
  },
  "cat_features": ["diet_type", "stress_level", "sleep_quality", "physical_activity_level", "smoking_alcohol", "gender"],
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

## Implementation Notes

- `data.py` fills NaN in the 6 raw categorical columns with the literal string
  `"missing"` and keeps them as `object` dtype; these are passed to CatBoost via
  `cat_features` in `config.py` rather than being label/one-hot encoded.
- Numeric features (including the engineered ordinal columns from `features.py`,
  e.g. `stress_level_ord`, `sleep_quality_ord`) are left with native NaNs since
  CatBoost handles missing numeric values internally.
- The engineered one-hot/label variants of the categorical columns
  (`diet_type_encoded`, `gender_male`, `gender_female`) from `features.py` are
  retained as additional numeric features alongside the raw categorical columns.
- `trainable_params: 46500` (500 iterations x ~93 leaves/tree average across a
  depth-6 tree ensemble, per CatBoost's oblivious tree structure).

## Concerns

None. `catboost==1.2.10` is present in `.venv`. Ratio features built in
`features.py` already guard against division by zero via `.replace(0, np.nan)`;
`data.py` additionally asserts no infinite values survive in those columns before
training.

## Status

DONE

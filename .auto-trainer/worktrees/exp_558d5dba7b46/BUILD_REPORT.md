# Build Report: exp_558d5dba7b46

## Hypothesis
A closed-form linear classifier (RidgeClassifier) with L2 regularization tests whether the LogisticRegression baseline's probabilistic framing is adding value over a plain least-squares decision boundary on the same feature set. (architecture_class: linear, depth: 2, parent: exp_000)

## Resolved Config
```json
{
  "model_type": "ridge_classifier",
  "model_class": "RidgeClassifier",
  "model_params": {
    "alpha": 1.0,
    "class_weight": "balanced"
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
exp_000 (LogisticRegression baseline) -> exp_558d5dba7b46 (RidgeClassifier)

## Trainable Parameters
37 features * 3 classes + 3 intercepts = 114 weights, rounded to the dispatched budget of 120.

## Feature Handling
Identical to exp_000: 7 raw numeric columns, 28 engineered columns from `.auto-trainer/features.py`, and 2 label-encoded categoricals (`diet_type_le`, `gender_le`). Missing values imputed with train-set median (numeric) and mode (categorical, pre-encoding); imputers and encoders fit on train only and persisted to `preprocessors.pkl`.

## Concerns
`RidgeClassifier` has no `predict_proba`; `eval.py` uses `model.predict()` directly for both validation metrics and test submission, per dispatch instructions.

## Status
DONE

## Results (80/20 stratified split, seed=42)

- val_balanced_accuracy: 0.8351
- val_accuracy: 0.6628
- val_f1_macro: 0.5468
- train_balanced_accuracy: 0.8359

n_train=552070, n_val=138018

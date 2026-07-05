# Build Report: exp_fb4cf63cdae9

## Hypothesis
SGDClassifier with log-loss and L1 penalty tests whether sparsity-inducing regularization on the linear decision boundary changes generalization versus the L2-regularized LogisticRegression baseline and RidgeClassifier sibling. (architecture_class: linear, depth: 3, parent: exp_000)

## Resolved Config
```json
{
  "model_type": "sgd_classifier_l1",
  "model_class": "SGDClassifier",
  "model_params": {
    "loss": "log_loss",
    "penalty": "l1",
    "alpha": 0.001,
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": 42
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
exp_000 (LogisticRegression baseline) -> exp_fb4cf63cdae9 (SGDClassifier L1)

## Trainable Parameters
37 features * 3 classes + 3 intercepts = 114 weights, rounded to the dispatched budget of 120.

## Feature Handling
Identical to exp_000 and exp_558d5dba7b46: 7 raw numeric columns, 28 engineered columns from `.auto-trainer/features.py`, and 2 label-encoded categoricals (`diet_type_le`, `gender_le`). Missing values imputed with train-set median (numeric) and mode (categorical, pre-encoding); imputers and encoders fit on train only and persisted to `preprocessors.pkl`.

## Concerns
`SGDClassifier(loss="log_loss")` supports `predict_proba`, but `eval.py` uses `model.predict()` for consistency with the linear-model sibling experiments and because the dispatched metrics (balanced_accuracy, accuracy, f1_macro) only require hard labels. val_balanced_accuracy dropped well below exp_558d5dba7b46, consistent with single-pass SGD optimization being noisier than Ridge's closed-form solve at this alpha/iteration budget.

## Status
DONE

## Results (80/20 stratified split, seed=42)

- val_balanced_accuracy: 0.6906
- val_accuracy: 0.8442
- val_f1_macro: 0.6455
- train_balanced_accuracy: 0.6934

n_train=552070, n_val=138018

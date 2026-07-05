# exp_000 — Baseline

Baseline experiment establishing the performance floor for 3-class health condition classification (at-risk, fit, unhealthy).

## Model

LogisticRegression, lbfgs solver, C=1.0, class_weight=balanced, max_iter=1000. sklearn 1.9 removed the `multi_class` parameter; multinomial behavior is now the default for lbfgs on multiclass targets, so it was dropped from model_params with no change in semantics.

## Features

37 total: 7 original numeric columns (sleep_duration, heart_rate, bmi, calorie_expenditure, step_count, exercise_duration, water_intake), 28 engineered columns from `.auto-trainer/features.py` (ordinal encodings, BMI/sleep/step binning, ratios, composite scores, interactions, deviations, missingness flags, diet/gender binary encodings), and 2 label-encoded categoricals (diet_type, gender). Missing values imputed with train-set median (numeric) and mode (categorical diet_type/gender before label encoding); imputation and encoders fit on train only and persisted to preprocessors.pkl for reuse on test.

trainable_params: 114

## Results (80/20 stratified split, seed=42)

- val_balanced_accuracy: 0.7545
- val_accuracy: 0.6605
- val_f1_macro: 0.5207
- train_balanced_accuracy: 0.7533

n_train=552070, n_val=138018

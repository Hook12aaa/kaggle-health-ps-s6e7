# exp_494543ee84f8 — SGDClassifier (linear)

Linear-class variant of exp_000, replacing LogisticRegression with SGDClassifier under log_loss (equivalent to logistic regression under SGD optimization) with elasticnet regularization.

## Model

SGDClassifier, loss=log_loss, penalty=elasticnet, alpha=0.0001, l1_ratio=0.5, max_iter=1000, class_weight=balanced, random_state=42, n_jobs=-1.

## Features

Same feature set as exp_000: 37 total (7 original numeric columns, 28 engineered columns from `.auto-trainer/features.py`, 2 label-encoded categoricals). Missing values imputed with train-set median (numeric) and mode (categorical diet_type/gender before label encoding); imputers/encoders fit on train only and persisted to preprocessors.pkl. Unlike exp_000, all numeric features are additionally passed through a StandardScaler fit on the imputed train set before being handed to SGDClassifier, since gradient-based linear solvers are sensitive to feature scale.

trainable_params: 120

## Parent Lineage

Parent: exp_000 (LogisticRegression baseline). architecture_class: linear.

## Results (80/20 stratified split, seed=42)

See metrics.json after run.sh executes.

## Concerns

None.

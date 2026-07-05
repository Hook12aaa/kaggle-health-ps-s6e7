# Auto-Train Final Report

## Competition
- **Task:** Health Condition Classification (at-risk, fit, unhealthy)
- **Metric:** balanced_accuracy (maximize)
- **Dataset:** 690,088 training rows, 295,753 test rows, 13 features

## Winner
- **Model:** LGBMClassifier (learning_rate=0.01, n_estimators=1000, max_depth=6)
- **Experiment:** exp_0534301d5668
- **Architecture class:** tree_based (depth 3)

## Metrics
| Metric | Baseline (LogReg) | Winner (LightGBM) | Improvement |
|--------|-------------------|-------------------|-------------|
| balanced_accuracy | 0.7545 | 0.9499 | +0.1954 (+25.9%) |
| accuracy | 0.6605 | 0.9380 | |
| f1_macro | 0.5207 | 0.8641 | |

## Experiment Tree Summary
- **Total experiments:** 12
- **Architecture classes explored:** 3 (linear, tree_based, catboost)
- **Convergence status:** CONVERGED
- **Pareto front:** 3 models

## Architecture Class Performance
| Class | Best balanced_accuracy | Status | Depth |
|-------|----------------------|--------|-------|
| catboost | 0.9495 | EXHAUSTED | 1 |
| linear | 0.8758 | EXHAUSTED | 3 |
| tree_based | 0.9499 | EXHAUSTED | 3 |

## Pareto Front
| Model | balanced_accuracy | Trainable Params |
|-------|-------------------|-----------------|
| LGBMClassifier | 0.9498 | 46,500 |
| SGDClassifier | 0.8758 | 120 |
| LGBMClassifier_lowlr | 0.9499 | 93,000 |

## Feature Engineering
- 28 engineered features from domain knowledge
- Key features: BMI categories, sleep adequacy bins, activity scores, lifestyle composites, ratio features
- Missing value indicators for columns with >5% missing
- Ordinal encoding for ordered categoricals

## Key Findings
1. Gradient boosting models (LightGBM, XGBoost, CatBoost) dominated linear models by ~7.5 percentage points on balanced_accuracy
2. All three GBDT variants performed within 0.05% of each other (0.9495-0.9499)
3. Linear models plateaued around 0.876 balanced_accuracy
4. Lower learning rate (0.01 vs 0.05) with more trees (1000 vs 500) gave marginal improvement
5. Deeper trees (max_depth=8) slightly hurt performance due to overfitting

## Submission
- File: submission.csv
- Format: id,health_condition
- Rows: 295,753

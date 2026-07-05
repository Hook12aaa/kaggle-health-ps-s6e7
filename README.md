# Kaggle Playground Series S6E7 -- Student Health Risk Prediction

This solution was created by [auto-model-trainer](https://github.com/Hook12aaa/auto-model-trainer), a Claude Code plugin for autonomous ML training. Starting from the raw objective, it explored three architecture classes (linear, tree_based, catboost) across 12 experiments before converging on an LGBMClassifier with a low learning rate.

The task is a multiclass problem separating three health conditions (at-risk, unhealthy, fit). The GBDT family dominated throughout: every gradient-boosted variant landed within 0.05% of each other at roughly 0.95 balanced_accuracy, a +25.9% jump over the linear baseline. Twenty-eight engineered features -- BMI categories, sleep adequacy bins, activity scores, and lifestyle composites -- carried most of that gain.

## Competition

Multiclass classification predicting `health_condition` (at-risk / unhealthy / fit). The evaluation metric is balanced_accuracy (maximize), scored over roughly 690K training rows and 296K test rows.

https://www.kaggle.com/competitions/playground-series-s6e7

## Results

**Public LB balanced_accuracy: 0.94967**

| Experiment | Class | CV balanced_accuracy |
|---|---|---|
| **LGBMClassifier_lowlr** | **tree_based** | **0.9499** |
| LGBMClassifier | tree_based | 0.9498 |
| XGBClassifier | tree_based | 0.9498 |
| LGBMClassifier_tuned | tree_based | 0.9497 |
| CatBoostClassifier | catboost | 0.9495 |
| LGBMClassifier_deep | tree_based | 0.9490 |
| SGDClassifier | linear | 0.8758 |
| RidgeClassifier | linear | 0.8351 |
| LogisticRegression | linear | 0.7545 |

## Project Structure

```
.
├── objective.yaml          # task definition consumed by the plugin
├── submission.csv          # final predictions (Public LB 0.94967)
├── final-report.md         # evidence trail: experiments, metrics, findings
└── .auto-trainer/          # autonomous run state
    ├── experiment-tree.json    # 12 experiments, Merkle lineage, Pareto front
    ├── feature-manifest.json   # 28 locked feature transformations
    ├── features.py             # feature engineering code
    ├── data-quality-report.json
    └── worktrees/              # per-variant isolated builds
```

## Usage

```
/auto-train objective.yaml
```

One entry point drives the full pipeline: data validation, feature engineering, baseline creation, experiment-tree exploration, two-tier convergence detection, and the final report with the Kaggle submission.

Plugin: https://github.com/Hook12aaa/auto-model-trainer

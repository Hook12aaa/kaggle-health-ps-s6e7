import os

WORKTREE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(WORKTREE_DIR, "..", "..", ".."))
FEATURES_MODULE_DIR = os.path.join(PROJECT_ROOT, ".auto-trainer")

CONFIG = {
    "model_type": "lightgbm_low_lr",
    "model_class": "LGBMClassifier",
    "model_params": {
        "objective": "multiclass",
        "num_class": 3,
        "n_estimators": 1000,
        "learning_rate": 0.01,
        "max_depth": 6,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "class_weight": "balanced",
        "random_state": 42,
        "verbosity": -1,
        "n_jobs": -1,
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
    "features_path": ".auto-trainer/features.py",
    "categorical_encode_columns": ["diet_type", "gender"],
    "categorical_drop_columns": [
        "diet_type",
        "gender",
        "stress_level",
        "sleep_quality",
        "physical_activity_level",
        "smoking_alcohol",
    ],
    "model_path": os.path.join(WORKTREE_DIR, "model.txt"),
    "preprocessors_path": os.path.join(WORKTREE_DIR, "preprocessors.pkl"),
    "val_predictions_path": os.path.join(WORKTREE_DIR, "val_predictions.npy"),
    "val_labels_path": os.path.join(WORKTREE_DIR, "val_labels.npy"),
    "metrics_path": os.path.join(WORKTREE_DIR, "metrics.json"),
    "submission_path": os.path.join(WORKTREE_DIR, "submission.csv"),
}

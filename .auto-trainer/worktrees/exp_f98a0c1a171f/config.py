import os

WORKTREE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(WORKTREE_DIR, "..", "..", ".."))
FEATURES_MODULE_DIR = os.path.join(PROJECT_ROOT, ".auto-trainer")

CONFIG = {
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
        "loss_function": "MultiClass",
    },
    "cat_features": [
        "diet_type",
        "stress_level",
        "sleep_quality",
        "physical_activity_level",
        "smoking_alcohol",
        "gender",
    ],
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
    "model_path": os.path.join(WORKTREE_DIR, "model.pkl"),
    "preprocessors_path": os.path.join(WORKTREE_DIR, "preprocessors.pkl"),
    "val_predictions_path": os.path.join(WORKTREE_DIR, "val_predictions.npy"),
    "val_labels_path": os.path.join(WORKTREE_DIR, "val_labels.npy"),
    "metrics_path": os.path.join(WORKTREE_DIR, "metrics.json"),
    "submission_path": os.path.join(WORKTREE_DIR, "submission.csv"),
}

import os

WORKTREE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(WORKTREE_DIR, "..", "..", ".."))

MODEL_TYPE = "lightgbm"
MODEL_CLASS = "LGBMClassifier"

MODEL_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 8,
    "num_leaves": 63,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "random_state": 42,
    "verbosity": -1,
    "n_jobs": -1,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
}

SPLIT_RATIO = 0.2
RANDOM_SEED = 42

TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"

TARGET_COLUMN = "health_condition"
PRIMARY_METRIC = "balanced_accuracy"
METRIC_DIRECTION = "maximize"

ID_COLUMN = "id"
PREDICTION_COLUMN = "health_condition"

FEATURES_PATH = ".auto-trainer/features.py"

MODEL_PATH = os.path.join(WORKTREE_DIR, "model.txt")
VAL_PREDICTIONS_PATH = os.path.join(WORKTREE_DIR, "val_predictions.npy")
VAL_LABELS_PATH = os.path.join(WORKTREE_DIR, "val_labels.npy")
LABEL_CLASSES_PATH = os.path.join(WORKTREE_DIR, "label_classes.json")
METRICS_PATH = os.path.join(WORKTREE_DIR, "metrics.json")
SUBMISSION_PATH = os.path.join(WORKTREE_DIR, "submission.csv")

CLASS_LABELS = ["at-risk", "fit", "unhealthy"]

RAW_NUMERIC_COLUMNS = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
]

RAW_CATEGORICAL_COLUMNS = [
    "diet_type",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "smoking_alcohol",
    "gender",
]

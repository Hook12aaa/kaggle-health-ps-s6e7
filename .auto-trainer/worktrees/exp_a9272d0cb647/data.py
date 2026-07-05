import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import config

PROJECT_ROOT = Path(config.PROJECT_ROOT)
FEATURES_MODULE_PATH = PROJECT_ROOT / config.FEATURES_PATH
FEATURE_MANIFEST_PATH = FEATURES_MODULE_PATH.parent / "feature-manifest.json"

sys.path.insert(0, str(FEATURES_MODULE_PATH.parent))
from features import engineer_features


def load_feature_whitelist():
    with open(FEATURE_MANIFEST_PATH) as f:
        manifest = json.load(f)
    return manifest["output_columns"]


def validate_domain_ranges(df):
    if (df["bmi"].dropna() <= 0).any():
        raise ValueError("bmi contains non-positive values")
    if (df["heart_rate"].dropna() <= 0).any():
        raise ValueError("heart_rate contains non-positive values")
    if (df["step_count"].dropna() < 0).any():
        raise ValueError("step_count contains negative values")
    if (df["exercise_duration"].dropna() < 0).any():
        raise ValueError("exercise_duration contains negative values")
    ratio_columns = [
        "calorie_per_step",
        "calorie_per_exercise_min",
        "steps_per_exercise_min",
        "sleep_exercise_ratio",
        "water_per_calorie",
    ]
    for col in ratio_columns:
        finite_values = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if (finite_values < 0).any():
            raise ValueError(f"{col} contains negative ratio values")


def build_feature_frame(df):
    engineered = engineer_features(df)
    validate_domain_ranges(engineered)
    whitelist = load_feature_whitelist()
    feature_columns = config.RAW_NUMERIC_COLUMNS + whitelist
    return engineered[feature_columns]


def load_train_val():
    train_path = PROJECT_ROOT / config.TRAIN_PATH
    df = pd.read_csv(train_path)

    label_encoder = LabelEncoder()
    label_encoder.fit(config.CLASS_LABELS)
    y = label_encoder.transform(df[config.TARGET_COLUMN])

    X = build_feature_frame(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=config.SPLIT_RATIO,
        random_state=config.RANDOM_SEED,
        stratify=y,
    )
    return X_train, X_val, y_train, y_val, label_encoder


def load_test():
    test_path = PROJECT_ROOT / config.TEST_PATH
    df = pd.read_csv(test_path)
    ids = df[config.ID_COLUMN]
    X_test = build_feature_frame(df)
    return ids, X_test

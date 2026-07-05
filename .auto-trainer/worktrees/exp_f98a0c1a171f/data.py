import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".auto-trainer"))

from features import engineer_features

from config import CONFIG


def _build_raw_features(df):
    df = engineer_features(df)
    for col in CONFIG["cat_features"]:
        df[col] = df[col].astype("object").fillna("missing")

    ratio_columns = [
        "calorie_per_step",
        "calorie_per_exercise_min",
        "steps_per_exercise_min",
        "sleep_exercise_ratio",
        "water_per_calorie",
    ]
    for col in ratio_columns:
        if np.isinf(df[col]).any():
            raise ValueError(f"engineered ratio column {col} contains infinite values")

    return df


def _feature_columns(df):
    exclude = {CONFIG["id_column"], CONFIG["target_column"]}
    return sorted(c for c in df.columns if c not in exclude)


def load_train_val_data():
    df = pd.read_csv(CONFIG["train_path"])
    df = _build_raw_features(df)

    feature_names = _feature_columns(df)
    X = df[feature_names]

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[CONFIG["target_column"]])

    with open(CONFIG["preprocessors_path"], "wb") as f:
        pickle.dump(
            {"target_encoder": target_encoder, "feature_names": feature_names}, f
        )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=CONFIG["split_ratio"],
        random_state=CONFIG["random_seed"],
        stratify=y,
    )

    return X_train, X_val, y_train, y_val, feature_names


def load_test_data():
    with open(CONFIG["preprocessors_path"], "rb") as f:
        preprocessors = pickle.load(f)

    df = pd.read_csv(CONFIG["test_path"])
    test_ids = df[CONFIG["id_column"]].values
    df = _build_raw_features(df)
    X_test = df[preprocessors["feature_names"]]

    return X_test, test_ids

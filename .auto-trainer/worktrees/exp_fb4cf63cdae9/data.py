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
    for col in CONFIG["categorical_encode_columns"]:
        df[col] = df[col].astype("object")
    return df


def _feature_columns(df):
    exclude = {CONFIG["id_column"], CONFIG["target_column"]}
    exclude.update(CONFIG["categorical_drop_columns"])
    return sorted(c for c in df.columns if c not in exclude)


def _fit_preprocessors(df):
    modes = {
        col: df[col].mode(dropna=True).iloc[0]
        for col in CONFIG["categorical_encode_columns"]
    }

    encoders = {}
    for col in CONFIG["categorical_encode_columns"]:
        filled = df[col].fillna(modes[col])
        encoder = LabelEncoder()
        encoder.fit(filled)
        encoders[col] = encoder

    df_encoded = df.copy()
    for col in CONFIG["categorical_encode_columns"]:
        filled = df_encoded[col].fillna(modes[col])
        df_encoded[f"{col}_le"] = encoders[col].transform(filled)
    df_encoded = df_encoded.drop(columns=CONFIG["categorical_drop_columns"])

    feature_names = sorted(
        c for c in df_encoded.columns
        if c not in {CONFIG["id_column"], CONFIG["target_column"]}
    )

    medians = {col: df_encoded[col].median() for col in feature_names}

    target_encoder = LabelEncoder()
    target_encoder.fit(df[CONFIG["target_column"]])

    return {
        "modes": modes,
        "encoders": encoders,
        "medians": medians,
        "feature_names": feature_names,
        "target_encoder": target_encoder,
    }


def _apply_preprocessors(df, preprocessors):
    df = df.copy()
    for col in CONFIG["categorical_encode_columns"]:
        filled = df[col].fillna(preprocessors["modes"][col])
        df[f"{col}_le"] = preprocessors["encoders"][col].transform(filled)
    df = df.drop(columns=CONFIG["categorical_drop_columns"])

    for col in preprocessors["feature_names"]:
        df[col] = df[col].fillna(preprocessors["medians"][col])

    return df[preprocessors["feature_names"]]


def load_train_val_data():
    df = pd.read_csv(CONFIG["train_path"])
    df = _build_raw_features(df)

    preprocessors = _fit_preprocessors(df)
    X = _apply_preprocessors(df, preprocessors)
    y = preprocessors["target_encoder"].transform(df[CONFIG["target_column"]])

    with open(CONFIG["preprocessors_path"], "wb") as f:
        pickle.dump(preprocessors, f)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=CONFIG["split_ratio"],
        random_state=CONFIG["random_seed"],
        stratify=y,
    )

    return X_train, X_val, y_train, y_val, preprocessors["feature_names"]


def load_test_data():
    with open(CONFIG["preprocessors_path"], "rb") as f:
        preprocessors = pickle.load(f)

    df = pd.read_csv(CONFIG["test_path"])
    test_ids = df[CONFIG["id_column"]].values
    df = _build_raw_features(df)
    X_test = _apply_preprocessors(df, preprocessors)

    return X_test, test_ids

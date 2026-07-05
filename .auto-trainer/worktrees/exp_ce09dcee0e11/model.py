from xgboost import XGBClassifier

from config import CONFIG


def get_model():
    return XGBClassifier(**CONFIG["model_params"])

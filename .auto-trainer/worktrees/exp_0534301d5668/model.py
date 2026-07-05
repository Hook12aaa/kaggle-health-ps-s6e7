from lightgbm import LGBMClassifier

from config import CONFIG


def get_model():
    return LGBMClassifier(**CONFIG["model_params"])

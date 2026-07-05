from lightgbm import LGBMClassifier

import config


def build_model():
    return LGBMClassifier(**config.MODEL_PARAMS)

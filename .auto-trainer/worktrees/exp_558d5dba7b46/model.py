from sklearn.linear_model import RidgeClassifier

from config import CONFIG


def get_model():
    return RidgeClassifier(**CONFIG["model_params"])

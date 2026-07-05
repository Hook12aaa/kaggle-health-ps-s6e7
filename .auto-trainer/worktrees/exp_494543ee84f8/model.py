from sklearn.linear_model import SGDClassifier

from config import CONFIG


def get_model():
    return SGDClassifier(**CONFIG["model_params"])

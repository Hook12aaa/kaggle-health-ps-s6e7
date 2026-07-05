from sklearn.linear_model import LogisticRegression

from config import CONFIG


def get_model():
    return LogisticRegression(**CONFIG["model_params"])

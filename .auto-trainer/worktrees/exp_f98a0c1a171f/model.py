from catboost import CatBoostClassifier

from config import CONFIG


def get_model():
    return CatBoostClassifier(
        cat_features=CONFIG["cat_features"],
        **CONFIG["model_params"],
    )

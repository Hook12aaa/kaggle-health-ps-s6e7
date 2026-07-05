import json

import numpy as np

import config
from data import load_train_val
from model import build_model


def main():
    X_train, X_val, y_train, y_val, label_encoder = load_train_val()

    model = build_model()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[],
    )

    val_predictions = model.predict(X_val)

    np.save(config.VAL_PREDICTIONS_PATH, val_predictions)
    np.save(config.VAL_LABELS_PATH, y_val)

    model.booster_.save_model(config.MODEL_PATH)

    with open(config.LABEL_CLASSES_PATH, "w") as f:
        json.dump(list(label_encoder.classes_), f)

    train_accuracy = model.score(X_train, y_train)
    val_accuracy = model.score(X_val, y_val)
    print(json.dumps({"epoch": "final", "train_accuracy": train_accuracy, "val_accuracy": val_accuracy}))


if __name__ == "__main__":
    main()

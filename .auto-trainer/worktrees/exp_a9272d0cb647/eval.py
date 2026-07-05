import json

import numpy as np
import pandas as pd
from lightgbm import Booster
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

import config
from data import load_test


def main():
    val_predictions = np.load(config.VAL_PREDICTIONS_PATH)
    val_labels = np.load(config.VAL_LABELS_PATH)

    with open(config.LABEL_CLASSES_PATH) as f:
        class_labels = json.load(f)

    metrics = {
        "balanced_accuracy": balanced_accuracy_score(val_labels, val_predictions),
        "accuracy": accuracy_score(val_labels, val_predictions),
        "f1_macro": f1_score(val_labels, val_predictions, average="macro"),
    }

    with open(config.METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics))

    booster = Booster(model_file=config.MODEL_PATH)
    ids, X_test = load_test()
    test_probabilities = booster.predict(X_test)
    test_predictions = np.argmax(test_probabilities, axis=1)
    test_labels = [class_labels[i] for i in test_predictions]

    submission = pd.DataFrame({
        config.ID_COLUMN: ids,
        config.PREDICTION_COLUMN: test_labels,
    })
    submission.to_csv(config.SUBMISSION_PATH, index=False)


if __name__ == "__main__":
    main()

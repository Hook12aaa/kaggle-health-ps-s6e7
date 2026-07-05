import json
import pickle

import numpy as np
import pandas as pd
from lightgbm import Booster
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)

from config import CONFIG
from data import load_test_data


def main():
    with open(CONFIG["preprocessors_path"], "rb") as f:
        preprocessors = pickle.load(f)
    target_encoder = preprocessors["target_encoder"]

    val_predictions = np.load(CONFIG["val_predictions_path"])
    val_labels = np.load(CONFIG["val_labels_path"])

    metrics = {
        "balanced_accuracy": balanced_accuracy_score(val_labels, val_predictions),
        "accuracy": accuracy_score(val_labels, val_predictions),
        "f1_macro": f1_score(val_labels, val_predictions, average="macro"),
        "classification_report": classification_report(
            val_labels,
            val_predictions,
            target_names=target_encoder.classes_.tolist(),
            output_dict=True,
        ),
    }

    with open(CONFIG["metrics_path"], "w") as f:
        json.dump(metrics, f, indent=2)

    booster = Booster(model_file=CONFIG["model_path"])
    X_test, test_ids = load_test_data()
    test_probabilities = booster.predict(X_test)
    test_predictions = np.argmax(test_probabilities, axis=1)
    test_labels = target_encoder.inverse_transform(test_predictions)

    submission = pd.DataFrame({
        CONFIG["id_column"]: test_ids,
        CONFIG["prediction_column"]: test_labels,
    })
    submission.to_csv(CONFIG["submission_path"], index=False)

    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}))


if __name__ == "__main__":
    main()

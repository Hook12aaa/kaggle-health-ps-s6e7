import json
import pickle

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

from config import CONFIG
from data import load_train_val_data
from model import get_model


def main():
    X_train, X_val, y_train, y_val, feature_names = load_train_val_data()

    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    model = get_model()
    model.fit(X_train, y_train, sample_weight=sample_weight)

    with open(CONFIG["model_path"], "wb") as f:
        pickle.dump({"model": model, "feature_names": feature_names}, f)

    val_predictions = model.predict(X_val)
    np.save(CONFIG["val_predictions_path"], val_predictions)
    np.save(CONFIG["val_labels_path"], y_val)

    train_predictions = model.predict(X_train)
    metrics = {
        "train_balanced_accuracy": balanced_accuracy_score(y_train, train_predictions),
        "val_balanced_accuracy": balanced_accuracy_score(y_val, val_predictions),
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_features": len(feature_names),
    }
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()

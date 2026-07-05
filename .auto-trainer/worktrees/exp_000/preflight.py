import os
import sys

from config import CONFIG, FEATURES_MODULE_DIR, PROJECT_ROOT


def main():
    required_paths = [
        os.path.join(PROJECT_ROOT, CONFIG["train_path"]),
        os.path.join(PROJECT_ROOT, CONFIG["test_path"]),
        os.path.join(FEATURES_MODULE_DIR, "features.py"),
    ]
    missing = [p for p in required_paths if not os.path.isfile(p)]
    if missing:
        sys.stderr.write(f"missing required paths: {missing}\n")
        sys.exit(1)

    sys.path.insert(0, FEATURES_MODULE_DIR)
    import features
    from sklearn.linear_model import LogisticRegression
    from model import get_model

    assert callable(features.engineer_features)
    assert isinstance(get_model(), LogisticRegression)

    print("preflight OK")


if __name__ == "__main__":
    main()

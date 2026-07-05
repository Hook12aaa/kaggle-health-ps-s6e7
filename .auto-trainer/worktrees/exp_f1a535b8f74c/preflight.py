import sys
from pathlib import Path

import config

PROJECT_ROOT = Path(config.PROJECT_ROOT)


def main():
    errors = []

    train_path = PROJECT_ROOT / config.TRAIN_PATH
    if not train_path.exists():
        errors.append(f"missing train data: {train_path}")

    test_path = PROJECT_ROOT / config.TEST_PATH
    if not test_path.exists():
        errors.append(f"missing test data: {test_path}")

    features_path = PROJECT_ROOT / config.FEATURES_PATH
    if not features_path.exists():
        errors.append(f"missing features module: {features_path}")

    manifest_path = features_path.parent / "feature-manifest.json"
    if not manifest_path.exists():
        errors.append(f"missing feature manifest: {manifest_path}")

    try:
        import lightgbm
    except ImportError as e:
        errors.append(f"lightgbm not importable: {e}")

    if errors:
        for error in errors:
            print(f"PREFLIGHT FAIL: {error}", file=sys.stderr)
        sys.exit(1)

    print("PREFLIGHT OK")


if __name__ == "__main__":
    main()

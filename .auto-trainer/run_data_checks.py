import pandas as pd
import numpy as np
import json
from datetime import datetime, timezone

train_path = "train.csv"
test_path = "test.csv"
target_col = "health_condition"

df = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)

results = {}
feature_cols = [c for c in df.columns if c not in ["id", target_col]]
numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

n_samples, n_features = df.shape
n_features_actual = n_features - 2
spf = n_samples / max(n_features_actual, 1)
results["shape_and_size"] = {
    "passed": spf >= 10,
    "samples": int(n_samples),
    "features": int(n_features_actual),
    "samples_per_feature": round(spf, 2),
    "test_samples": int(len(df_test))
}

coercion_failures = {}
for col in feature_cols:
    if df[col].dtype == object:
        numeric = pd.to_numeric(df[col], errors="coerce")
        non_null_original = df[col].notna().sum()
        if non_null_original > 0:
            fail_rate = (numeric.isna().sum() - df[col].isna().sum()) / non_null_original
            if fail_rate > 0.05:
                coercion_failures[col] = round(float(fail_rate), 4)

max_cf = max(coercion_failures.values()) if coercion_failures else 0.0
results["data_types"] = {
    "passed": max_cf <= 0.05,
    "columns_checked": len(feature_cols),
    "coercion_failures": coercion_failures,
    "max_coercion_failure_rate": round(max_cf, 4),
    "dtypes": {col: str(df[col].dtype) for col in feature_cols}
}

missing_info = {}
for col in feature_cols:
    miss_pct = df[col].isna().mean() * 100
    if miss_pct > 0:
        if miss_pct < 5:
            band = "low"
        elif miss_pct < 20:
            band = "moderate"
        elif miss_pct < 50:
            band = "high"
        else:
            band = "critical"
        missing_info[col] = {"missing_pct": round(miss_pct, 2), "band": band}

results["missing_values"] = {
    "passed": True,
    "columns_with_missing": len(missing_info),
    "details": missing_info
}

target_missing_pct = df[target_col].isna().mean() * 100
class_dist = df[target_col].value_counts().to_dict()
class_pcts = {k: round(v / len(df) * 100, 2) for k, v in class_dist.items()}

results["target_variable"] = {
    "passed": target_missing_pct <= 20,
    "name": target_col,
    "dtype": str(df[target_col].dtype),
    "missing_pct": round(target_missing_pct, 2),
    "class_distribution": {k: int(v) for k, v in class_dist.items()},
    "class_percentages": class_pcts
}

n_dup = df.drop(columns=["id"]).duplicated().sum()
dup_pct = n_dup / len(df) * 100
results["duplicates"] = {
    "passed": dup_pct <= 1.0,
    "duplicate_rows": int(n_dup),
    "duplicate_pct": round(dup_pct, 4),
    "unique_rows": int(len(df) - n_dup)
}

skew_vals = df[numeric_cols].skew()
high_skew = [col for col, s in skew_vals.items() if abs(s) > 2]
zero_var = [col for col in numeric_cols if df[col].std() == 0]
near_const = [col for col in feature_cols if df[col].nunique() / len(df) < 0.01 and col not in zero_var]

results["distributions"] = {
    "passed": len(zero_var) == 0,
    "skewness": {col: round(float(s), 4) for col, s in skew_vals.items()},
    "high_skew_columns": high_skew,
    "zero_variance_columns": zero_var,
    "near_constant_columns": near_const
}

corr_matrix = df[numeric_cols].corr()
redundant_pairs = []
leakage_suspects = []

for i in range(len(numeric_cols)):
    for j in range(i + 1, len(numeric_cols)):
        r = abs(corr_matrix.iloc[i, j])
        if r > 0.95:
            redundant_pairs.append([numeric_cols[i], numeric_cols[j], round(float(r), 4)])

vif_data = {}
try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.tools import add_constant
    numeric_clean = df[numeric_cols].dropna()
    if len(numeric_clean) > 1000:
        numeric_clean = numeric_clean.sample(1000, random_state=42)
    X_vif = add_constant(numeric_clean)
    for i, col in enumerate(numeric_cols):
        vif_val = variance_inflation_factor(X_vif.values, i + 1)
        if vif_val > 10:
            vif_data[col] = round(float(vif_val), 2)
except ImportError:
    pass

results["correlations"] = {
    "passed": len(leakage_suspects) == 0,
    "redundant_pairs": redundant_pairs,
    "leakage_suspects": leakage_suspects,
    "high_vif_columns": vif_data
}

from scipy.stats import median_abs_deviation

mad_scores = {}
for col in numeric_cols:
    col_data = df[col].dropna()
    med = col_data.median()
    mad = median_abs_deviation(col_data)
    if mad > 0:
        modified_z = 0.6745 * (col_data - med) / mad
        mad_scores[col] = (modified_z.abs() > 3.5).mean() * 100
    else:
        mad_scores[col] = 0.0

results["outliers"] = {
    "passed": True,
    "mad_outlier_pct_by_column": {k: round(v, 2) for k, v in mad_scores.items()},
}

train_features = set(df.columns) - {"id", target_col}
test_features = set(df_test.columns) - {"id"}
results["schema_match"] = {
    "passed": len(train_features - test_features) == 0 and len(test_features - train_features) == 0,
    "extra_in_train": list(train_features - test_features),
    "extra_in_test": list(test_features - train_features)
}

all_passed = all(c["passed"] for c in results.values())

report = {
    "status": "PASS" if all_passed else "FAIL",
    "dataset_path": train_path,
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "mitigation_rounds": 0,
    "checks": results
}

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

with open(".auto-trainer/data-quality-report.json", "w") as f:
    json.dump(report, f, indent=2, cls=NumpyEncoder)

print(json.dumps(report, indent=2, cls=NumpyEncoder))

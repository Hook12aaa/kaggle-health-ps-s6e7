import numpy as np
import pandas as pd


def engineer_features(df):
    df = df.copy()

    ordinal_maps = {
        "stress_level": {"low": 0, "medium": 1, "high": 2},
        "sleep_quality": {"poor": 0, "average": 1, "good": 2},
        "physical_activity_level": {"sedentary": 0, "moderate": 1, "active": 2},
        "smoking_alcohol": {"no": 0, "occasional": 1, "yes": 2},
    }

    for col, mapping in ordinal_maps.items():
        df[f"{col}_ord"] = df[col].map(mapping)

    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 25, 30, 100],
        labels=[0, 1, 2, 3],
    ).astype("float")

    df["sleep_adequate"] = pd.cut(
        df["sleep_duration"],
        bins=[0, 6, 9, 100],
        labels=[0, 1, 2],
    ).astype("float")

    df["steps_category"] = pd.cut(
        df["step_count"],
        bins=[-1, 5000, 7500, 10000, 100000],
        labels=[0, 1, 2, 3],
    ).astype("float")

    df["calorie_per_step"] = df["calorie_expenditure"] / df["step_count"].replace(0, np.nan)

    df["calorie_per_exercise_min"] = df["calorie_expenditure"] / df["exercise_duration"].replace(0, np.nan)

    df["steps_per_exercise_min"] = df["step_count"] / df["exercise_duration"].replace(0, np.nan)

    df["activity_score"] = (
        df["step_count"] / 10000.0
        + df["exercise_duration"] / 60.0
        + df["physical_activity_level_ord"]
    )

    df["lifestyle_score"] = (
        df["sleep_quality_ord"]
        - df["stress_level_ord"]
        + df["physical_activity_level_ord"]
        - df["smoking_alcohol_ord"]
    )

    df["health_index"] = (
        df["sleep_quality_ord"]
        + df["physical_activity_level_ord"]
        - df["stress_level_ord"]
        - df["smoking_alcohol_ord"]
        + (1.0 - df["bmi_category"] / 3.0)
    )

    df["stress_sleep_interaction"] = df["stress_level_ord"] * df["sleep_quality_ord"]

    df["bmi_heart_rate"] = df["bmi"] * df["heart_rate"]

    df["sleep_exercise_ratio"] = df["sleep_duration"] / df["exercise_duration"].replace(0, np.nan)

    df["water_per_calorie"] = df["water_intake"] / df["calorie_expenditure"].replace(0, np.nan)

    df["hr_deviation_from_normal"] = np.abs(df["heart_rate"] - 72.0)

    df["bmi_deviation"] = np.abs(df["bmi"] - 22.0)

    for col in ["sleep_duration", "calorie_expenditure", "water_intake",
                 "stress_level", "sleep_quality", "physical_activity_level"]:
        if df[col].isna().mean() > 0.05:
            df[f"{col}_missing"] = df[col].isna().astype(int)

    df["diet_type_encoded"] = (df["diet_type"] == "veg").astype(int)
    df["gender_male"] = (df["gender"] == "male").astype(int)
    df["gender_female"] = (df["gender"] == "female").astype(int)

    return df

import numpy as np

def apply_stress(df, scenario):
    df = df.copy()

    if scenario == "mild_recession":
        df["default_prob"] *= 1.15

    elif scenario == "severe_recession":
        df["default_prob"] *= 1.35

    elif scenario == "youth_shock":
        df.loc[df["AGE"] < 30, "default_prob"] *= 1.4

    elif scenario == "credit_crunch":
        df["default_prob"] *= 1.2

    elif scenario == "confidence_break":
        noise = np.random.normal(0, 0.05, size=len(df))
        df["default_prob"] = np.clip(df["default_prob"] + noise, 0, 1)

    df["default_prob"] = np.clip(df["default_prob"], 0, 1)
    return df
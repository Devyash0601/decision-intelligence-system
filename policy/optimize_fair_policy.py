import pandas as pd
import numpy as np
import lightgbm as lgb
from itertools import product

DATA_PATH = "data/credit_default.csv"
MODEL_PATH = "baseline/artifacts/lgb_baseline.txt"
TARGET = "default payment next month"
GROUP_COL = "SEX"

PROFIT_GOOD = 20_000
LOSS_BAD = -100_000

FAIRNESS_GAP_LIMIT = 0.05

THRESHOLDS = np.linspace(0.05, 0.95, 40)

df = pd.read_csv(DATA_PATH)
df = df.drop(columns=["ID"])

model = lgb.Booster(model_file=MODEL_PATH)

X = df.drop(columns=[TARGET])
df["default_prob"] = model.predict(X)

groups = sorted(df[GROUP_COL].unique())


def simulate(df, thresholds):
    df = df.copy()
    df["decision"] = "REJECT"

    for g, t in thresholds.items():
        mask = (df[GROUP_COL] == g) & (df["default_prob"] < t)
        df.loc[mask, "decision"] = "APPROVE"

    df["profit"] = np.where(
        df["decision"] == "APPROVE",
        np.where(df[TARGET] == 1, LOSS_BAD, PROFIT_GOOD),
        0,
    )

    metrics = {}

    for g in groups:
        gdf = df[df[GROUP_COL] == g]
        approved = gdf[gdf["decision"] == "APPROVE"]

        metrics[g] = {
            "approval_rate": len(approved) / len(gdf),
            "default_rate": approved[TARGET].mean() if len(approved) > 0 else 0,
        }

    approval_gap = abs(
        metrics[groups[0]]["approval_rate"]
        - metrics[groups[1]]["approval_rate"]
    )

    return {
        "profit": df["profit"].sum(),
        "approval_gap": approval_gap,
        "metrics": metrics,
    }


best = None

for t1, t2 in product(THRESHOLDS, THRESHOLDS):
    thresholds = {
        groups[0]: t1,
        groups[1]: t2,
    }

    result = simulate(df, thresholds)

    if result["approval_gap"] > FAIRNESS_GAP_LIMIT:
        continue

    if best is None or result["profit"] > best["profit"]:
        best = {
            "thresholds": thresholds,
            **result,
        }


print("\n FAIRNESS-CONSTRAINED OPTIMAL POLICY\n")

if best is None:
    print(" No feasible policy satisfies fairness constraint.")
else:
    print("Thresholds:")
    for g, t in best["thresholds"].items():
        print(f"  Group {g}: {t:.3f}")

    print(f"\nTotal Profit: {best['profit']:,}")
    print(f"Approval Rate Gap: {best['approval_gap']:.4f}")

    for g in groups:
        m = best["metrics"][g]
        print(
            f"Group {g} → Approval: {m['approval_rate']:.3f}, "
            f"Default (approved): {m['default_rate']:.3f}"
        )
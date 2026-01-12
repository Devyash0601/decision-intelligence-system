

import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path

DATA_PATH = Path("data/credit_default.csv")
MODEL_PATH = Path("baseline/artifacts/lgb_baseline.txt")

df = pd.read_csv(DATA_PATH)
df = df.drop(columns=["ID"])

TARGET = "default payment next month"
GROUP_COL = "SEX"   # fairness group

X = df.drop(columns=[TARGET])
y = df[TARGET]

model = lgb.Booster(model_file=str(MODEL_PATH))
df["default_prob"] = model.predict(X)

def profit(decision, defaulted):
    if decision == "APPROVE":
        return -100_000 if defaulted else 20_000
    if decision == "REVIEW":
        return -20_000 if defaulted else 5_000
    return 0


thresholds = np.linspace(0.05, 0.8, 40)

records = []

for t in thresholds:
    df["decision"] = np.where(
        df["default_prob"] < t, "APPROVE", "REJECT"
    )

    df["profit"] = df.apply(
        lambda r: profit(r["decision"], r[TARGET] == 1),
        axis=1
    )

    
    total_profit = df["profit"].sum()
    approval_rate = (df["decision"] == "APPROVE").mean()
    default_rate = df.loc[df["decision"] == "APPROVE", TARGET].mean()

    
    group_stats = (
        df.groupby(GROUP_COL)["decision"]
        .apply(lambda s: (s == "APPROVE").mean())
    )

    approval_gap = group_stats.max() - group_stats.min()

    records.append({
        "threshold": t,
        "total_profit": total_profit,
        "approval_rate": approval_rate,
        "default_rate_approved": default_rate,
        "approval_rate_gap": approval_gap,
    })

curve = pd.DataFrame(records)


print("\n POLICY CURVE SUMMARY\n")

best_profit = curve.loc[curve["total_profit"].idxmax()]
fair_point = curve[curve["approval_rate_gap"] < 0.05].iloc[-1]

print("🔥 Max Profit Point")
print(best_profit, "\n")

print("⚖️ Fairness-Constrained Point (approval gap < 5%)")
print(fair_point)

OUT_PATH = Path("policy/policy_curve_results.csv")
curve.to_csv(OUT_PATH, index=False)

print(f"\n Full policy curve saved to: {OUT_PATH.resolve()}")
import pandas as pd
import lightgbm as lgb
from pathlib import Path

from policy.decision_policy import (
    decide_action,
    learn_policy_thresholds,
)

DATA_PATH = Path("data/credit_default.csv")
MODEL_PATH = Path("baseline/artifacts/lgb_baseline.txt")

df = pd.read_csv(DATA_PATH)
df = df.drop(columns=["ID"])

TARGET = "default payment next month"
X = df.drop(columns=[TARGET])
y = df[TARGET].values

model = lgb.Booster(model_file=str(MODEL_PATH))
df["default_prob"] = model.predict(X)


policy = learn_policy_thresholds(
    probs=df["default_prob"].values,
    labels=y,
)

t_approve = policy["approve_threshold"]
t_review = policy["review_threshold"]

print("\n🎯 Learned Policy Thresholds")
print(f"APPROVE < {t_approve:.3f}")
print(f"REVIEW  < {t_review:.3f}")
print(f"Expected Profit: {policy['expected_profit']:,}")

def apply_policy(p):
    if p < t_approve:
        return "approve"
    elif p < t_review:
        return "review"
    return "reject"

df["decision"] = df["default_prob"].apply(apply_policy)


def simulate_profit(row):
    defaulted = row[TARGET] == 1
    decision = row["decision"]

    if decision == "approve":
        return -100_000 if defaulted else 20_000
    if decision == "review":
        return -20_000 if defaulted else 5_000
    return 0

df["profit"] = df.apply(simulate_profit, axis=1)


print("\n Decision Distribution")
print(df["decision"].value_counts(normalize=True))

print("\n Default Rate by Decision")
print(df.groupby("decision")[TARGET].mean())

print("\nFinancial Impact")
print(f"Total Profit: {df['profit'].sum():,}")
print(f"Average Profit per Customer: {df['profit'].mean():,.0f}")
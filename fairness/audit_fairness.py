import pandas as pd
import lightgbm as lgb
from policy.decision_policy import decide_action

df = pd.read_csv("data/credit_default.csv")
df = df.drop(columns=["ID"])

TARGET = "default payment next month"
SENSITIVE_ATTR = "SEX"

X = df.drop(columns=[TARGET])
y = df[TARGET]

model = lgb.Booster(model_file="baseline/artifacts/lgb_baseline.txt")

df["default_prob"] = model.predict(X)
df["decision"] = df["default_prob"].apply(decide_action)


def approval_rate(group):
    return (group["decision"] == "approve").mean()

def default_rate_given_approved(group):
    approved = group[group["decision"] == "approve"]
    if len(approved) == 0:
        return 0
    return approved[TARGET].mean()

def avg_profit(group):
    def profit(row):
        if row["decision"] == "APPROVE":
            return -100_000 if row[TARGET] == 1 else 20_000
        if row["decision"] == "REVIEW":
            return -20_000 if row[TARGET] == 1 else 5_000
        return 0

    return group.apply(profit, axis=1).mean()


results = []

for value, group in df.groupby(SENSITIVE_ATTR):
    results.append({
        "group": value,
        "approval_rate": approval_rate(group),
        "default_rate_approved": default_rate_given_approved(group),
        "avg_profit_per_customer": avg_profit(group),
        "count": len(group),
    })

audit_df = pd.DataFrame(results)


print("\n⚖️ FAIRNESS AUDIT REPORT (by SEX)\n")
print(audit_df)

print("\n Parity Gaps")
print("Approval rate gap:",
      audit_df["approval_rate"].max() - audit_df["approval_rate"].min())
print("Default rate gap (approved only):",
      audit_df["default_rate_approved"].max() - audit_df["default_rate_approved"].min())
print("Profit gap:",
      audit_df["avg_profit_per_customer"].max() - audit_df["avg_profit_per_customer"].min())
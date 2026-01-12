import numpy as np
import pandas as pd
import lightgbm as lgb


df = pd.read_csv("data/credit_default.csv")
df = df.drop(columns=["ID"])

TARGET = "default payment next month"
X = df.drop(columns=[TARGET])
y = df[TARGET]

model = lgb.Booster(model_file="baseline/artifacts/lgb_baseline.txt")
df["default_prob"] = model.predict(X)


def simulate_profit(df, t1, t2):
    profit = 0
    approved = 0
    approved_defaults = 0
    reviewed = 0

    for _, row in df.iterrows():
        p = row["default_prob"]
        defaulted = row[TARGET] == 1

        if p < t1:
            approved += 1
            profit += -100_000 if defaulted else 20_000
            approved_defaults += int(defaulted)

        elif p < t2:
            reviewed += 1
            profit += -20_000 if defaulted else 5_000

    default_rate = approved_defaults / approved if approved > 0 else 0
    review_rate = reviewed / len(df)

    return profit, default_rate, review_rate

results = []

for t1 in np.arange(0.05, 0.6, 0.05):
    for t2 in np.arange(t1 + 0.05, 0.9, 0.05):

        profit, default_rate, review_rate = simulate_profit(df, t1, t2)

        #constraints
        if default_rate > 0.08:   # max 8% default on approvals
            continue
        if review_rate > 0.25:    # max 25% manual reviews
            continue

        results.append({
            "t_approve": round(t1, 2),
            "t_review": round(t2, 2),
            "profit": profit,
            "default_rate": default_rate,
            "review_rate": review_rate
        })

results_df = pd.DataFrame(results).sort_values("profit", ascending=False)

print("\n BEST POLICY FOUND")
print(results_df.head(1))

results_df.to_csv("decision_intelligence/optimization/policy_search_results.csv", index=False)
import pandas as pd
from stress_scenarios import apply_stress

POLICY = pd.read_csv(
    "decision_intelligence/optimization/policy_search_results.csv"
).iloc[0]

t1, t2 = POLICY["t_approve"], POLICY["t_review"]

df = pd.read_csv("data/credit_default.csv")
df["default_prob"] = pd.read_csv(
    "decision_intelligence/predictions.csv"
)["default_prob"]

TARGET = "default payment next month"

def decide(p):
    if p < t1:
        return "APPROVE"
    elif p < t2:
        return "REVIEW"
    return "REJECT"

SCENARIOS = [
    "mild_recession",
    "severe_recession",
    "youth_shock",
    "credit_crunch",
    "confidence_break"
]

results = []

for s in SCENARIOS:
    stressed = apply_stress(df, s)
    stressed["decision"] = stressed["default_prob"].apply(decide)

    approved = stressed[stressed["decision"] == "APPROVE"]

    results.append({
        "scenario": s,
        "approval_rate": len(approved) / len(stressed),
        "default_rate": approved[TARGET].mean(),
    })

report = pd.DataFrame(results)
report.to_csv("decision_intelligence/stress/stress_results.csv", index=False)

print("\n STRESS TEST RESULTS")
print(report)
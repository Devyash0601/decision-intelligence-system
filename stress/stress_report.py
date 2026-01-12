import pandas as pd

df = pd.read_csv("decision_intelligence/stress/stress_results.csv")

print("\n POLICY RESILIENCE REPORT\n")

for _, row in df.iterrows():
    print(
        f"{row['scenario']:20} | "
        f"Approval: {row['approval_rate']:.2f} | "
        f"Default: {row['default_rate']:.2f}"
    )

print("\n⚠️ Key Insight:")
print(
    "As economic stress increases, approval rate drops "
    "while default risk among approved rises — "
    "indicating the need for adaptive thresholds."
)
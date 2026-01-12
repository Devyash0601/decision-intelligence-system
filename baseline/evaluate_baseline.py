import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    precision_recall_curve,
)
import matplotlib.pyplot as plt


df = pd.read_csv("data/credit_default.csv")
df = df.drop(columns=["ID"])

TARGET = "default payment next month"
X = df.drop(columns=[TARGET])
y = df[TARGET]

model = lgb.Booster(model_file="baseline/artifacts/lgb_baseline.txt")


scores = model.predict(X)

auc = roc_auc_score(y, scores)
print(f"\n📊 Full Dataset AUC: {auc:.4f}")

precision, recall, _ = precision_recall_curve(y, scores)

plt.figure(figsize=(6,4))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve")
plt.tight_layout()
plt.show()


threshold = 0.5
pred_labels = (scores >= threshold).astype(int)

print("\n Classification Report @ threshold=0.5")
print(classification_report(y, pred_labels))
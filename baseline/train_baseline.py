import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from pathlib import Path


DATA_PATH = Path("data/credit_default.csv")
df = pd.read_csv(DATA_PATH)

TARGET = "default payment next month"


df = df.drop(columns=["ID"])

X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbosity": -1,
}

train_data = lgb.Dataset(X_train, label=y_train)
valid_data = lgb.Dataset(X_valid, label=y_valid)

print("🚀 Training LightGBM baseline...")

model = lgb.train(
    params,
    train_data,
    num_boost_round=500,
    valid_sets=[valid_data],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50),
        lgb.log_evaluation(period=50),
    ],
)


preds = model.predict(X_valid)
auc = roc_auc_score(y_valid, preds)

print(f"\n LightGBM Baseline AUC: {auc:.4f}")

ARTIFACT_DIR = Path("baseline/artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

model_path = ARTIFACT_DIR / "lgb_baseline.txt"
model.save_model(model_path)

print(f" Model saved to {model_path}")
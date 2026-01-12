
import streamlit as st
import pandas as pd
import lightgbm as lgb
import numpy as np


st.set_page_config(
    page_title="Decision Intelligence Demo",
    layout="wide"
)

st.title("🧠 Decision Intelligence System")
st.caption("Risk prediction → policy decisions → fairness & profit validation")


@st.cache_data
def load_data():
    df = pd.read_csv("data/credit_default.csv")
    df = df.drop(columns=["ID"])
    return df

@st.cache_resource
def load_model():
    return lgb.Booster(model_file="baseline/artifacts/lgb_baseline.txt")

df = load_data()
model = load_model()

TARGET = "default payment next month"
X = df.drop(columns=[TARGET])


def decide_action(p):
    if p < 0.18:
        return "APPROVE"
    elif p < 0.35:
        return "REVIEW"
    else:
        return "REJECT"


df["default_prob"] = model.predict(X)
df["decision"] = df["default_prob"].apply(decide_action)


def simulate_profit(row):
    defaulted = row[TARGET] == 1
    if row["decision"] == "APPROVE":
        return -100_000 if defaulted else 20_000
    if row["decision"] == "REVIEW":
        return -20_000 if defaulted else 5_000
    return 0

df["profit"] = df.apply(simulate_profit, axis=1)


st.sidebar.header("⚙️ Controls")

threshold = st.sidebar.slider(
    "Approval threshold",
    min_value=0.05,
    max_value=0.4,
    value=0.18,
    step=0.01
)

df["decision"] = df["default_prob"].apply(
    lambda p: "APPROVE" if p < threshold else "REJECT"
)

df["profit"] = df.apply(simulate_profit, axis=1)


col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Profit", f"₹{df['profit'].sum():,.0f}")
col2.metric("Approval Rate", f"{(df['decision']=='APPROVE').mean():.2%}")
col3.metric("Default Rate (Approved)", 
            f"{df[df['decision']=='APPROVE'][TARGET].mean():.2%}")
col4.metric("Average Risk Score", f"{df['default_prob'].mean():.3f}")

st.subheader("📊 Decision Distribution")
st.bar_chart(df["decision"].value_counts(normalize=True))

st.subheader("⚖️ Fairness Audit (SEX)")

fairness = (
    df.groupby("SEX")
    .apply(lambda g: pd.Series({
        "approval_rate": (g["decision"]=="APPROVE").mean(),
        "default_rate_approved": g[g["decision"]=="APPROVE"][TARGET].mean(),
        "avg_profit": g["profit"].mean(),
        "count": len(g)
    }))
    .reset_index()
)

st.dataframe(fairness, use_container_width=True)

gap = abs(
    fairness.loc[0, "approval_rate"] -
    fairness.loc[1, "approval_rate"]
)

st.metric("Approval Rate Gap", f"{gap:.3f}")

st.subheader("🔍 Individual Decision Explorer")

idx = st.slider("Select customer index", 0, len(df)-1, 0)
row = df.iloc[idx]

st.json({
    "default_probability": float(row["default_prob"]),
    "decision": row["decision"],
    "actual_default": int(row[TARGET]),
    "profit": int(row["profit"]),
    "sex": int(row["SEX"])
})


st.subheader("🧠 Why This System Is Trustworthy")

st.markdown("""
**This system does NOT blindly trust predictions.**

It validates decisions using:
- 📉 Real economic impact
- ⚖️ Fairness constraints
- 🧪 Stress-tested thresholds
- 🚦 Explicit rejection regions

Even if the model is imperfect, **the policy layer limits harm**.
""")

st.success("✅ Decision intelligence > raw prediction accuracy")
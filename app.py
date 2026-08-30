"""
Step 3: Simple web app to show predictions.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from train_model import load_data, add_features

st.set_page_config(page_title="Stock Price Predictor", layout="centered")

st.title("📈 Stock Next-Day Price Predictor")
st.caption("A learning project — NOT financial advice. Predicts next day's closing price and direction using historical patterns.")

try:
    reg_model = joblib.load("stock_model.pkl")
    clf_model = joblib.load("direction_model.pkl")
    feature_cols = joblib.load("feature_cols.pkl")
except FileNotFoundError:
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

df = load_data()
df_feat = add_features(df)

st.subheader("Recent Price History")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df["Date"].tail(200), df["Close"].tail(200))
ax.set_xlabel("Date")
ax.set_ylabel("Close Price")
st.pyplot(fig)

# Predict next day using the latest available row of features
latest_features = df_feat[feature_cols].iloc[[-1]]
price_prediction = reg_model.predict(latest_features)[0]
direction_prediction = clf_model.predict(latest_features)[0]
direction_proba = clf_model.predict_proba(latest_features)[0]

last_actual = df["Close"].iloc[-1]
change = price_prediction - last_actual
pct_change = (change / last_actual) * 100

st.subheader("Prediction")
col1, col2, col3 = st.columns(3)
col1.metric("Last Close", f"{last_actual:.2f}")
col2.metric("Predicted Next Close", f"{price_prediction:.2f}", f"{change:+.2f}")
col3.metric("Predicted % Change", f"{pct_change:+.2f}%")

direction_label = "📈 UP" if direction_prediction == 1 else "📉 DOWN"
confidence = direction_proba[direction_prediction] * 100
st.metric("Predicted Direction (tomorrow)", direction_label, f"{confidence:.1f}% model confidence")

st.info(
    "⚠️ This is a portfolio/learning project. Real stock prediction is extremely "
    "hard due to market noise, news events, and randomness — no model reliably "
    "beats the market. Use this to demonstrate ML pipeline skills, not to trade."
)

with st.expander("📊 Model Evaluation Notes (read this before showing anyone your project!)"):
    st.markdown(
        "- A high R² score on exact price prediction is **misleading** on stock "
        "data, because tomorrow's price is naturally close to today's price. "
        "The real test is beating a **naive baseline** (predicting tomorrow = today), "
        "which is genuinely very hard.\n"
        "- The direction model is evaluated against a **majority-class baseline** "
        "(always guessing the more common outcome), which is a fairer comparison "
        "than raw accuracy.\n"
        "- Run `python train_model.py` in your terminal to see both baselines "
        "printed alongside the model's actual performance."
    )


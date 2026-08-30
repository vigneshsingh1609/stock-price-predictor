"""
Step 2: Feature engineering + train models on stock data.

Trains TWO models:
1. Regression model -> predicts next day's exact closing price
2. Classification model -> predicts whether price goes UP or DOWN tomorrow
   (often more realistic/achievable than exact price prediction)

Run this AFTER generate_data.py (or after you place your own data.csv here).
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report
import joblib


def load_data(path="data.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def compute_rsi(close, period=14):
    """Relative Strength Index - momentum indicator (0-100).
    Above 70 = often considered 'overbought', below 30 = 'oversold'."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(close, fast=12, slow=26, signal=9):
    """MACD - trend-following momentum indicator."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def add_features(df):
    df = df.copy()

    # Lag features: yesterday's, 2-days-ago price etc.
    for lag in [1, 2, 3, 5]:
        df[f"lag_{lag}"] = df["Close"].shift(lag)

    # Rolling averages - capture trend
    df["ma_5"] = df["Close"].rolling(5).mean()
    df["ma_10"] = df["Close"].rolling(10).mean()
    df["ma_20"] = df["Close"].rolling(20).mean()

    # Volatility - how much price is swinging
    df["volatility_5"] = df["Close"].rolling(5).std()

    # Daily % change
    df["pct_change"] = df["Close"].pct_change()

    # Technical indicators - commonly used in real finance/trading
    df["rsi_14"] = compute_rsi(df["Close"])
    macd_line, signal_line, hist = compute_macd(df["Close"])
    df["macd"] = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"] = hist

    # Targets:
    df["target_price"] = df["Close"].shift(-1)                       # regression target
    df["target_direction"] = (df["target_price"] > df["Close"]).astype(int)  # 1 = up, 0 = down/flat

    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLS = [
    "lag_1", "lag_2", "lag_3", "lag_5",
    "ma_5", "ma_10", "ma_20",
    "volatility_5", "pct_change",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "Volume"
]


def train():
    df = load_data()
    df = add_features(df)

    feature_cols = [c for c in FEATURE_COLS if c in df.columns]

    X = df[feature_cols]
    y_price = df["target_price"]
    y_dir = df["target_direction"]

    # IMPORTANT: time-series data -> don't shuffle randomly, split by time
    split_idx = int(len(df) * 0.85)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_price_train, y_price_test = y_price.iloc[:split_idx], y_price.iloc[split_idx:]
    y_dir_train, y_dir_test = y_dir.iloc[:split_idx], y_dir.iloc[split_idx:]

    # ---- Model 1: Regression (predict exact next-day price) ----
    reg_model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
    reg_model.fit(X_train, y_price_train)
    preds = reg_model.predict(X_test)

    mae = mean_absolute_error(y_price_test, preds)
    r2 = r2_score(y_price_test, preds)
    naive_preds = df["Close"].iloc[split_idx:]
    naive_mae = mean_absolute_error(y_price_test, naive_preds)

    print("=== Regression Model (predicting exact price) ===")
    print(f"Test MAE: {mae:.2f}")
    print(f"Test R2 score: {r2:.4f}")
    print(f"Naive baseline MAE (tomorrow = today): {naive_mae:.2f}")
    if mae < naive_mae:
        print("-> Model BEATS the naive baseline.")
    else:
        print("-> Model does NOT beat the naive baseline.")
        print("   (Expected: stock prices are close to a random walk, so beating")
        print("    naive 'tomorrow=today' is genuinely hard - this is a real,")
        print("    well-documented finding in finance, not a bug in your code.)")

    # ---- Model 2: Classification (predict up/down direction) ----
    clf_model = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42, class_weight="balanced")
    clf_model.fit(X_train, y_dir_train)
    dir_preds = clf_model.predict(X_test)

    acc = accuracy_score(y_dir_test, dir_preds)
    majority_baseline = max(y_dir_test.mean(), 1 - y_dir_test.mean())

    print("\n=== Classification Model (predicting Up/Down direction) ===")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Majority-class baseline (always guess the more common outcome): {majority_baseline:.4f}")
    if acc > majority_baseline:
        print("-> Model BEATS the majority-class baseline.")
    else:
        print("-> Model does NOT beat the majority-class baseline.")
    print("\nDetailed report:")
    print(classification_report(y_dir_test, dir_preds, target_names=["Down", "Up"]))

    joblib.dump(reg_model, "stock_model.pkl")
    joblib.dump(clf_model, "direction_model.pkl")
    joblib.dump(feature_cols, "feature_cols.pkl")
    print("Saved reg model -> stock_model.pkl, classifier -> direction_model.pkl")

    return reg_model, clf_model, feature_cols, df


if __name__ == "__main__":
    train()

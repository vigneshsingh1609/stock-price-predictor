"""
Step 1: Get stock data.

Option A (RECOMMENDED, easiest): Use the `yfinance` library to auto-download
    real data - no manual downloading needed, no Yahoo subscription needed.
    Run:  python generate_data.py --real RELIANCE.NS
    (swap RELIANCE.NS for any ticker: TCS.NS, AAPL, TSLA, MSFT, ^NSEI, etc.)

    Note: Yahoo Finance's website download button now requires a paid Gold
    subscription, but the `yfinance` library still works for free by
    fetching the same data programmatically.

Option B (alternative real data): Use Kaggle - search "stock market dataset"
    on kaggle.com, download the CSV, rename it to data.csv, place it here.
    Make sure it has at least 'Date' and 'Close' columns.

Option C (to test the pipeline right now without internet):
    This script generates realistic-looking SYNTHETIC stock data so you can
    run the whole pipeline today. Replace it with real data (Option A or B)
    before you put this on your resume/GitHub.
"""

import sys
import numpy as np
import pandas as pd


def fetch_real_data(ticker, period="5y"):
    try:
        import yfinance as yf
    except ImportError:
        print("yfinance not installed. Run: pip install yfinance")
        sys.exit(1)

    print(f"Downloading {ticker} data from Yahoo Finance...")
    df = yf.download(ticker, period=period, progress=False)

    if df.empty:
        print(f"No data found for ticker '{ticker}'. Check the symbol and try again.")
        sys.exit(1)

    df = df.reset_index()
    # yfinance sometimes returns multi-level columns - flatten if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df[["Date", "Close", "Volume"]]
    return df

def generate_synthetic_stock_data(days=1500, start_price=1500, seed=42):
    np.random.seed(seed)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=days, freq="B")  # business days
    n = len(dates)  # actual number of dates generated (freq rounding can differ slightly from `days`)

    # Simulate price using a random walk + slight upward drift + seasonal noise
    daily_returns = np.random.normal(loc=0.0004, scale=0.015, size=n)
    price = start_price * (1 + daily_returns).cumprod()

    volume = np.random.randint(100000, 5000000, size=n)

    df = pd.DataFrame({
        "Date": dates,
        "Close": price,
        "Volume": volume
    })
    return df

if __name__ == "__main__":
    if "--real" in sys.argv:
        idx = sys.argv.index("--real")
        ticker = sys.argv[idx + 1] if len(sys.argv) > idx + 1 else "RELIANCE.NS"
        df = fetch_real_data(ticker)
    else:
        print("Generating SYNTHETIC data (no real market patterns).")
        print("For real data instead, run: python generate_data.py --real RELIANCE.NS\n")
        df = generate_synthetic_stock_data()

    df.to_csv("data.csv", index=False)
    print(f"Saved {len(df)} rows to data.csv")
    print(df.head())

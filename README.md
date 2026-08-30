# 📈 Stock Next-Day Price Predictor
**🔗 Live Demo:** [Try the app here](https://stock-price-predictor-wayiyongtncrxpqkvpqlqg.streamlit.app)
A beginner-friendly, end-to-end machine learning project that predicts:
1. The next day's closing price (regression)
2. Whether the price will go UP or DOWN tomorrow (classification)

...using historical price patterns, moving averages, and technical
indicators (RSI, MACD).

## Why this project?

This project demonstrates the full ML pipeline that recruiters look for:
1. Data collection & cleaning (real market data via `yfinance`)
2. Feature engineering (lag features, moving averages, RSI, MACD)
3. Two models trained and evaluated against **proper baselines**
4. Honest interpretation of results (see "Key Finding" below)
5. Deployment as an interactive web app

## Project Structure

```
stock-predictor/
├── generate_data.py     # Fetches real data via yfinance, or generates synthetic data
├── train_model.py       # Feature engineering + trains regression & classification models
├── app.py                # Streamlit web app for predictions
├── requirements.txt
└── README.md
```

## How to Run (step by step)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get data
**Option A — Real data (recommended):**
```bash
python generate_data.py --real RELIANCE.NS
```
(swap `RELIANCE.NS` for any ticker: `TCS.NS`, `AAPL`, `TSLA`, `^NSEI`, etc.
`.NS` suffix = NSE-listed Indian stocks; no suffix needed for US tickers.)

Note: Yahoo Finance's website "Download" button now requires a paid Gold
subscription — this project avoids that by using the free `yfinance`
library instead, which fetches the same data programmatically.

**Option B — Synthetic data (to test the pipeline without internet):**
```bash
python generate_data.py
```

### 3. Train the models
```bash
python train_model.py
```
This trains both models and prints their performance **against fair
baselines** — this comparison is what makes the project credible.

### 4. Launch the app
```bash
streamlit run app.py
```
Opens a browser with a chart, next-day price prediction, and direction
prediction (Up/Down).

## Key Finding (worth mentioning in interviews!)

On real RELIANCE.NS data, the regression model achieved **R² = 0.93**,
which looks impressive — but its MAE (16.36) was actually *higher* than
a naive baseline of just predicting "tomorrow = today" (MAE 13.99).

This is a well-documented, genuine finding in finance, not a bug:
short-term stock prices behave close to a **random walk**, so a high R²
on next-day price is mostly explained by today's price being a strong
predictor of tomorrow's — not by the model learning a real edge. The
honest conclusion is: **beating a naive baseline is the real bar, and
it's genuinely hard**, which is exactly why very few systematic
strategies consistently beat the market.

Being able to explain *why* a good-looking metric can be misleading is
a stronger signal to interviewers than a cherry-picked "high accuracy"
number.

## How to make this resume-ready

1. Use real data (already the default — see Option A above).
2. **Deploy it** for free on [Streamlit Community Cloud](https://streamlit.io/cloud)
   so you have a live link to share.
3. Push to GitHub with this README.
4. In interviews, lead with the **Key Finding** above — it shows judgement,
   not just modeling ability.
5. Optional further upgrades:
   - Add an LSTM model and compare it to RandomForest
   - Try multiple stocks and let the user pick one in the app
   - Backtest a simple trading strategy based on the direction model
     (with clear disclaimers that it's for learning, not real trading)

## Disclaimer
This project is for educational/portfolio purposes only. It is not
financial advice, and should not be used to make real investment decisions.


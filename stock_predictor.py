"""
Simple Stock Price Prediction Project
-------------------------------------
Predicts the NEXT day's closing price using past prices.

Setup:
    pip install yfinance pandas scikit-learn matplotlib

Run:
    python stock_predictor.py            # defaults to AAPL
    python stock_predictor.py TSLA       # any ticker (e.g. RELIANCE.NS for NSE India)
"""

import sys
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

TICKER = sys.argv[1] if len(sys.argv) > 1 else "AAPL"

# 1. Get data -----------------------------------------------------------
df = yf.download(TICKER, period="5y", auto_adjust=True, progress=False)
if df.empty:
    sys.exit(f"No data found for {TICKER}")
if isinstance(df.columns, pd.MultiIndex):      # newer yfinance versions
    df.columns = df.columns.get_level_values(0)
df = df[["Close"]].copy()

# 2. Create features (simple inputs the model learns from) --------------
df["lag_1"] = df["Close"].shift(1)             # yesterday's price
df["lag_2"] = df["Close"].shift(2)
df["lag_3"] = df["Close"].shift(3)
df["ma_5"] = df["Close"].rolling(5).mean()     # 5-day average
df["ma_20"] = df["Close"].rolling(20).mean()   # 20-day average
df["target"] = df["Close"].shift(-1)           # tomorrow's price (what we predict)

features = ["Close", "lag_1", "lag_2", "lag_3", "ma_5", "ma_20"]
latest_row = df[features].dropna().iloc[[-1]]  # today's data, used for the final forecast
df = df.dropna()

# 3. Split by time (never shuffle time-series data) ---------------------
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]

# 4. Train the model ----------------------------------------------------
model = LinearRegression()
model.fit(train[features], train["target"])

# 5. Evaluate -----------------------------------------------------------
preds = model.predict(test[features])
mae = mean_absolute_error(test["target"], preds)
naive_mae = mean_absolute_error(test["target"], test["Close"])  # "tomorrow = today" baseline

print(f"Ticker: {TICKER}")
print(f"Model MAE:          {mae:.2f}")
print(f"Naive baseline MAE: {naive_mae:.2f}  (predict tomorrow = today)")

# 6. Predict next trading day -------------------------------------------
next_price = model.predict(latest_row)[0]
print(f"Last close:         {df['Close'].iloc[-1]:.2f}")
print(f"Predicted next day: {next_price:.2f}")

# 7. Plot ---------------------------------------------------------------
plt.figure(figsize=(11, 5))
plt.plot(test.index, test["target"], label="Actual")
plt.plot(test.index, preds, label="Predicted", alpha=0.8)
plt.title(f"{TICKER}: Actual vs Predicted Next-Day Close")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.savefig("prediction.png")
plt.show()

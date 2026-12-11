# Stock Price Prediction (Simple)

A beginner-friendly Python project that predicts the **next trading day's closing price** of a stock using a Linear Regression model.

## Features

- Downloads 5 years of historical data automatically (via `yfinance`)
- Builds simple features: previous closing prices and moving averages
- Trains and tests a Linear Regression model (time-based split)
- Compares the model against a "tomorrow = today" baseline
- Predicts the next day's price and saves a chart (`prediction.png`)

## Project Structure

```
.
├── stock_predictor.py   # main script
├── README.md
└── prediction.png       # generated after running
```

## Requirements

- Python 3.8+
- Internet connection (to download stock data)

## Installation

```bash
pip install yfinance pandas scikit-learn matplotlib
```

## Usage

Default (Apple stock):

```bash
python stock_predictor.py
```

Any other ticker:

```bash
python stock_predictor.py TSLA
python stock_predictor.py RELIANCE.NS    # NSE India
python stock_predictor.py TCS.NS
```

## Example Output

```
Ticker: AAPL
Model MAE:          2.35
Naive baseline MAE: 2.31  (predict tomorrow = today)
Last close:         195.40
Predicted next day: 195.87
```

*(Numbers are illustrative; yours will differ.)*

## How It Works

1. **Data**: Daily closing prices are downloaded for the last 5 years.
2. **Features**: Today's close, the previous 2 days' closes, and the 5-day and 20-day moving averages.
3. **Target**: The next day's closing price.
4. **Split**: First 80% of the data for training, last 20% for testing. Data is never shuffled, since order matters in time series.
5. **Model**: Linear Regression from scikit-learn.
6. **Evaluation**: Mean Absolute Error (MAE), compared with a naive baseline.

## Limitations

- Stock prices are heavily influenced by news, earnings, and market sentiment, none of which this model sees.
- Linear Regression on price history often performs about the same as the naive baseline.
- Predictions are for learning purposes only.

## Ideas for Improvement

- Try `RandomForestRegressor` or `XGBoost`
- Add features such as volume, RSI, or MACD
- Predict price direction (up/down) as a classification problem
- Use an LSTM neural network
- Add a simple web UI with Streamlit

## Disclaimer

This project is for **educational purposes only** and is **not financial advice**. Do not use it to make real investment decisions.

## License

MIT, free to use and modify.

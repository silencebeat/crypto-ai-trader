import os
from datetime import datetime, timedelta
import pandas as pd
import requests

from src.crypto_ai.features import build_features
from src.crypto_ai.model import TraderModel
from src.crypto_ai.backtest import Backtester
from src.crypto_ai.backtest_viz import visualize_backtest

# -------------------------------
# 1. Fetch data dari Binance
# -------------------------------
def fetch_binance_klines(symbol="BTCUSDT", interval="5m", days=365):
    url = "https://api.binance.com/api/v3/klines"
    end_time = int(datetime.utcnow().timestamp() * 1000)
    start_time = int((datetime.utcnow() - timedelta(days=days)).timestamp() * 1000)
    all_klines = []

    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1000
        }
        resp = requests.get(url, params=params)
        data = resp.json()
        if not data:
            break
        all_klines += data
        last_time = data[-1][0]
        start_time = last_time + 1
        if len(data) < 1000:
            break

    df = pd.DataFrame(all_klines, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","qav","num_trades","taker_base_vol","taker_quote_vol","ignore"
    ])
    df = df[["open_time","open","high","low","close","volume"]]
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df[["open","high","low","close","volume"]] = df[["open","high","low","close","volume"]].astype(float)
    return df

data_file = "data/btc_usdt_5m_last1year.csv"
os.makedirs("data", exist_ok=True)
if not os.path.exists(data_file):
    print("Fetching data from Binance...")
    df = fetch_binance_klines()
    df.to_csv(data_file, index=False)
else:
    df = pd.read_csv(data_file)
    print("Using existing CSV:", data_file)

# -------------------------------
# 2. Build features
# -------------------------------
X = build_features(df)

# -------------------------------
# 3. Build labels
# -------------------------------
def build_labels(df, horizon=5, thresh=0.002):
    close = df["close"].reset_index(drop=True)
    future_close = close.shift(-horizon)
    ret = (future_close - close)/close
    labels = pd.Series(index=close.index, dtype="object")
    labels[ret > thresh] = "BUY"
    labels[ret < -thresh] = "SELL"
    labels[(ret <= thresh) & (ret >= -thresh)] = "HOLD"
    return labels.fillna("HOLD")

y = build_labels(df)

# -------------------------------
# 4. Train RandomForest
# -------------------------------
model_path = "models/crypto_rf_balanced.joblib"
os.makedirs("models", exist_ok=True)
model = TraderModel()
model.fit(X, y)
model.save(model_path)
print("Model saved to:", model_path)

# -------------------------------
# 5. Backtest
# -------------------------------
bt = Backtester(data_file, model_path=model_path, initial_cash=10000)
bt.run()
print("Backtest summary:", bt.summary())

# -------------------------------
# 6. Visualisasi
# -------------------------------
visualize_backtest(data_file, model_path=model_path)

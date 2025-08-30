from __future__ import annotations
import requests
import pandas as pd
import time
import os
from typing import Optional

BINANCE_BASE = os.environ.get("BINANCE_API_BASE", "https://api.binance.com")

def get_klines(symbol: str = "BTCUSDT", interval: str = "1m", limit: int = 500) -> pd.DataFrame:
    """
    Ambil historical klines dari Binance REST API.
    Returns DataFrame with columns: open_time, open, high, low, close, volume
    """
    url = f"{BINANCE_BASE}/api/v3/klines"
    params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame(data, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","qav","num_trades","taker_base_vol","taker_quote_vol","ignore"
    ])
    df = df[["open_time","open","high","low","close","volume"]].astype({
        "open_time": int, "open": float, "high": float, "low": float, "close": float, "volume": float
    })
    return df

def get_latest_close(symbol: str = "BTCUSDT", interval: str = "1m") -> float:
    df = get_klines(symbol=symbol, interval=interval, limit=2)
    # return last close
    return float(df.iloc[-1]["close"])

def stream_polling_predict(predict_fn, symbol: str = "BTCUSDT", interval: str = "1m", poll_seconds: Optional[int] = None):
    """
    Poll klines periodically and call predict_fn(df) for latest data.
    poll_seconds default: derived from interval (1m -> 60s, 5m -> 300s)
    """
    if poll_seconds is None:
        if interval.endswith("m"):
            poll_seconds = int(interval[:-1]) * 60
        elif interval.endswith("h"):
            poll_seconds = int(interval[:-1]) * 3600
        else:
            poll_seconds = 60
    while True:
        try:
            df = get_klines(symbol=symbol, interval=interval, limit=200)
            signal = predict_fn(df)
            yield signal
        except Exception as e:
            print("Error polling klines:", e)
        time.sleep(poll_seconds)

import requests
import pandas as pd
import time
from datetime import datetime, timedelta

def get_historical_klines(symbol="BTCUSDT", interval="5m", start_time=None, end_time=None):
    """
    Ambil klines historis dari Binance API
    start_time, end_time dalam timestamp (ms)
    """
    url = "https://api.binance.com/api/v3/klines"
    limit = 1000  # max per request
    all_klines = []

    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": limit
        }
        if start_time:
            params["startTime"] = int(start_time)
        if end_time:
            params["endTime"] = int(end_time)

        resp = requests.get(url, params=params)
        data = resp.json()
        if not data:
            break
        all_klines += data
        # update start_time untuk request berikutnya
        last_time = data[-1][0]
        start_time = last_time + 1
        time.sleep(0.1)  # rate limit
        if len(data) < limit:
            break

    df = pd.DataFrame(all_klines, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","qav","num_trades","taker_base_vol","taker_quote_vol","ignore"
    ])
    df = df[["open_time","open","high","low","close","volume"]]
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df[["open","high","low","close","volume"]] = df[["open","high","low","close","volume"]].astype(float)
    return df

if __name__ == "__main__":
    symbol = "BTCUSDT"
    interval = "5m"
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=365)  # 1 year
    start_ts = int(start_date.timestamp() * 1000)
    end_ts = int(end_date.timestamp() * 1000)

    print(f"Fetching {symbol} klines from {start_date} to {end_date}")
    df = get_historical_klines(symbol=symbol, interval=interval, start_time=start_ts, end_time=end_ts)

    output_file = f"data/btc_usdt_5m_last1year.csv"
    df.to_csv(output_file, index=False)
    print(f"Saved CSV: {output_file}")

import os
from crypto_ai.data import get_klines

def test_get_klines():
    # basic smoke test (uses public binance endpoint)
    df = get_klines(symbol="BTCUSDT", interval="1m", limit=2)
    assert not df.empty
    assert set(["open_time","open","high","low","close","volume"]).issubset(df.columns)

from __future__ import annotations
import pandas as pd
import numpy as np

try:
    import ta
    HAVE_TA = True
except Exception:
    HAVE_TA = False

def SMA(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()

def RSI(series: pd.Series, window: int = 14) -> pd.Series:
    if HAVE_TA:
        return ta.momentum.rsi(series, window=window)
    # simple RSI implementation
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(window=window, min_periods=1).mean()
    ma_down = down.rolling(window=window, min_periods=1).mean()
    rs = ma_up / (ma_down + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)

def MACD(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    if HAVE_TA:
        macd = ta.trend.MACD(series, window_slow=slow, window_fast=fast, window_sign=signal)
        return pd.DataFrame({"macd": macd.macd(), "macd_signal": macd.macd_signal()})
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": macd, "macd_signal": macd_signal})

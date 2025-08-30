from __future__ import annotations
import pandas as pd
import numpy as np
from .indicators import SMA, RSI, MACD

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input df: must contain 'close','high','low','volume'
    Returns features DataFrame (aligned with original index)
    """
    df = df.copy().reset_index(drop=True)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]

    features = pd.DataFrame(index=df.index)
    features["close"] = close
    features["pct_change_1"] = close.pct_change().fillna(0)
    
    # SMA
    features["sma_7"] = SMA(close, 7)
    features["sma_21"] = SMA(close, 21)
    
    # EMA (Exponential Moving Average)
    features["ema_7"] = close.ewm(span=7, adjust=False).mean()
    features["ema_21"] = close.ewm(span=21, adjust=False).mean()
    
    # Bollinger Bands
    sma_21 = close.rolling(21).mean()
    std_21 = close.rolling(21).std()
    features["bb_upper"] = sma_21 + 2*std_21
    features["bb_lower"] = sma_21 - 2*std_21
    features["bb_width"] = features["bb_upper"] - features["bb_lower"]
    
    # OBV (On-Balance Volume)
    obv = [0]
    for i in range(1, len(close)):
        if close[i] > close[i-1]:
            obv.append(obv[-1] + vol[i])
        elif close[i] < close[i-1]:
            obv.append(obv[-1] - vol[i])
        else:
            obv.append(obv[-1])
    features["obv"] = obv
    
    # RSI & MACD
    features["rsi_14"] = RSI(close, 14)
    macd_df = MACD(close)
    features["macd"] = macd_df["macd"]
    features["macd_signal"] = macd_df["macd_signal"]
    
    # Volume
    features["vol"] = vol
    
    # SMA difference
    features["sma_diff"] = features["sma_7"] - features["sma_21"]
    
    # Fill NA
    features = features.bfill().fillna(0)
    
    return features

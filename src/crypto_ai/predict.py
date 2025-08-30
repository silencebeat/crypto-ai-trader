from __future__ import annotations
import argparse
import time
import pandas as pd
from .data import get_klines, stream_polling_predict
from .features import build_features
from .model import TraderModel, DEFAULT_MODEL_PATH

def predict_from_df(df):
    feat = build_features(df)
    model = TraderModel.load()
    # use last row as current features
    X = feat.iloc[[-1]]
    pred, probs = model.predict(X)
    out = {"signal": pred[0]}
    # if prob available, include max prob
    if probs is not None:
        out["confidence"] = float(probs.max())
    else:
        out["confidence"] = None
    return out

def loop_polling(symbol="BTCUSDT", interval="1m"):
    for signal in stream_polling_predict(predict_from_df, symbol=symbol, interval=interval):
        print("Realtime signal:", signal)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1m")
    args = parser.parse_args()
    loop_polling(symbol=args.symbol, interval=args.interval)

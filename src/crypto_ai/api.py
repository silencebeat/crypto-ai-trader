from __future__ import annotations
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from .data import get_klines
from .features import build_features
from .model import TraderModel
from .strategy import simple_action_from_signal

app = FastAPI(title="Crypto AI Trader API")

class PredictOut(BaseModel):
    signal: str
    confidence: float | None

@app.get("/predict", response_model=PredictOut)
def predict(symbol: str = Query("BTCUSDT"), interval: str = Query("1m")):
    try:
        df = get_klines(symbol=symbol, interval=interval, limit=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    feat = build_features(df)
    model = TraderModel.load()
    X = feat.iloc[[-1]]
    pred, probs = model.predict(X)
    conf = None
    if probs is not None:
        conf = float(probs.max())
    return PredictOut(signal=pred[0], confidence=conf)

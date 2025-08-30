from __future__ import annotations
import argparse
import pandas as pd
import numpy as np
from .features import build_features
from .model import TraderModel, DEFAULT_MODEL_PATH
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

def build_labels(df: pd.DataFrame, horizon: int = 5, thresh: float = 0.002) -> pd.Series:
    """
    Improved labeling:
      - horizon: lookahead steps (candle)
      - thresh: ±0.2% return threshold (dapat disesuaikan)
      - Membuat sinyal BUY/SELL lebih seimbang
    """
    close = df["close"].reset_index(drop=True)
    future_close = close.shift(-horizon)
    ret = (future_close - close) / close

    labels = pd.Series(index=close.index, dtype="object")
    labels[ret > thresh] = "BUY"
    labels[ret < -thresh] = "SELL"
    labels[(ret <= thresh) & (ret >= -thresh)] = "HOLD"

    # fill any remaining NA (biasanya di akhir dataset)
    labels = labels.fillna("HOLD")

    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="CSV file with OHLCV (open_time,open,high,low,close,volume)")
    parser.add_argument("--model-out", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--thresh", type=float, default=0.001)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    feat = build_features(df)
    labels = build_labels(df, horizon=args.horizon, thresh=args.thresh)

    # align
    X = feat.iloc[:-args.horizon]
    y = labels.iloc[:-args.horizon]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = TraderModel()
    model.fit(X_train, y_train)

    preds, _ = model.predict(X_val)
    print("Accuracy:", accuracy_score(y_val, preds))
    print(classification_report(y_val, preds))

    model.save(args.model_out)
    print("Model saved to:", args.model_out)

if __name__ == "__main__":
    main()

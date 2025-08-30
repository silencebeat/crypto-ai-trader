from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
from .backtest import Backtester, simple_action_from_signal
from .features import build_features
from .model import TraderModel

def visualize_backtest(csv_file: str, model_path: str = None):
    df = pd.read_csv(csv_file)
    bt = Backtester(df, model_path)
    
    # hitung portfolio
    bt.run()
    portfolio = pd.Series(bt.portfolio_values, index=df.index)

    # prediksi sinyal untuk visualisasi
    features = build_features(df)
    model = TraderModel.load(model_path) if model_path else TraderModel()
    signals = []
    for i in range(len(features)):
        X = features.iloc[[i]]
        pred, _ = model.predict(X)
        signals.append(pred[0])
    signals = pd.Series(signals, index=df.index)

    # Plot harga dan sinyal
    plt.figure(figsize=(14,6))
    plt.plot(df["close"], label="Close Price", color="blue")
    
    buy_idx = signals[signals=="BUY"].index
    sell_idx = signals[signals=="SELL"].index
    plt.scatter(buy_idx, df["close"].iloc[buy_idx], marker="^", color="green", label="BUY", s=100)
    plt.scatter(sell_idx, df["close"].iloc[sell_idx], marker="v", color="red", label="SELL", s=100)
    
    plt.title("Crypto Price & Trading Signals")
    plt.xlabel("Time Index")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot portfolio value
    plt.figure(figsize=(14,6))
    plt.plot(portfolio, label="Portfolio Value", color="purple")
    plt.title("Portfolio Value Over Time")
    plt.xlabel("Time Index")
    plt.ylabel("Portfolio Value")
    plt.legend()
    plt.grid(True)
    plt.show()

    print("Backtest summary:", bt.summary())

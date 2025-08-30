from __future__ import annotations
import pandas as pd
import numpy as np
from .features import build_features
from .model import TraderModel
from .strategy import simple_action_from_signal

class Backtester:
    def __init__(self, df, model_path: str = None, initial_cash: float = 10000):
        """
        df: historical OHLCV data (DataFrame) atau path CSV (str)
        model_path: path ke model (RandomForest)
        initial_cash: modal awal simulasi
        """
        # jika df adalah string path, baca CSV
        if isinstance(df, str):
            df = pd.read_csv(df)

        self.df = df.reset_index(drop=True)
        self.features = build_features(self.df)
        self.model = TraderModel.load(model_path) if model_path else TraderModel()
        self.cash = initial_cash
        self.position = 0  # jumlah unit crypto
        self.portfolio_values = []

    def run(self):
        for i in range(len(self.features)):
            X = self.features.iloc[[i]]
            pred, _ = self.model.predict(X)
            signal = simple_action_from_signal(pred[0])
            price = self.df.iloc[i]["close"]

            # eksekusi sederhana
            if signal == "OPEN_LONG" and self.cash > 0:
                self.position = self.cash / price
                self.cash = 0
            elif signal == "OPEN_SHORT" and self.position > 0:
                self.cash = self.position * price
                self.position = 0

            # nilai portfolio sekarang
            total_value = self.cash + self.position * price
            self.portfolio_values.append(total_value)

        return pd.Series(self.portfolio_values, index=self.df.index)

    def summary(self):
        portfolio = pd.Series(self.portfolio_values)
        returns = portfolio.pct_change().fillna(0)
        total_return = (portfolio.iloc[-1] - portfolio.iloc[0]) / portfolio.iloc[0]
        annualized_vol = returns.std() * np.sqrt(252 * 24 * 60)  # rough approximation per minute
        sharpe = total_return / (annualized_vol + 1e-8)
        return {
            "total_return": float(total_return),
            "sharpe_ratio": float(sharpe),
            "final_portfolio_value": float(portfolio.iloc[-1])
        }

def run_backtest(csv_file: str, model_path: str = None):
    df = pd.read_csv(csv_file)
    bt = Backtester(df, model_path)
    bt.run()
    summary = bt.summary()
    print("Backtest Summary:")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")
    return bt

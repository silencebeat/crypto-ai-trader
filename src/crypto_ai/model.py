from __future__ import annotations
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

DEFAULT_MODEL_PATH = os.environ.get("CRYPTO_MODEL_PATH", "models/crypto_rf_balanced.joblib")

class TraderModel:
    def __init__(self, clf=None):
        # Balanced class_weight untuk minoritas class BUY/SELL
        self.clf = clf or RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.clf.fit(X, y)

    def predict(self, X: pd.DataFrame):
        preds = self.clf.predict(X)
        probs = None
        if hasattr(self.clf, "predict_proba"):
            probs = self.clf.predict_proba(X)
        return preds, probs

    def save(self, path: str = DEFAULT_MODEL_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.clf, path)

    @staticmethod
    def load(path: str = DEFAULT_MODEL_PATH) -> "TraderModel":
        clf = joblib.load(path)
        return TraderModel(clf)

"""Blend model components (and optionally the market) with a calibrated multinomial logistic model.

Taking logs of each component's probabilities and fitting a multinomial logistic
regression is a log-linear opinion pool: it learns how much to trust each source
and recalibrates in one step. It is always trained on earlier, out-of-sample rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def features(df: pd.DataFrame, use_market: bool) -> np.ndarray:
    cols = [np.log(df[[f"dc_{k}" for k in "HDA"]].clip(EPS).to_numpy()), (df[["elo_diff"]].to_numpy() / 100.0)]
    if use_market:
        cols.append(np.log(df[[f"mkt_{k}" for k in "HDA"]].clip(EPS).to_numpy()))
    return np.hstack(cols)


def elo_features(df: pd.DataFrame) -> np.ndarray:
    return df[["elo_diff"]].to_numpy() / 100.0


class Blender:
    def __init__(self, kind: str = "model", alpha: float = 1e-3):
        assert kind in {"model", "market_blend", "elo"}
        self.kind = kind
        self.lr = LogisticRegression(alpha=alpha, max_iter=5000)

    def _x(self, df):
        if self.kind == "elo":
            return elo_features(df)
        return features(df, use_market=self.kind == "market_blend")

    def fit(self, df: pd.DataFrame) -> "Blender":
        self.lr.fit(self._x(df), df["result"].to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(self._x(df))

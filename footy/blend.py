"""Blend model components (and optionally the market) with a calibrated multinomial logistic model.

Taking logs of each component's probabilities and fitting a multinomial logistic
regression is a log-linear opinion pool: it learns how much to trust each source
and recalibrates in one step. It is always trained on earlier, out-of-sample rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-6
PROB_MODELS_ALL = ["dc", "bp", "nb", "wb"]
RATING_COLS = ["massey_diff", "massey_off_diff", "massey_def_diff", "colley_diff", "pi_gd"]
FORM_COLS = ["form_gf_diff", "form_ga_diff", "form_sf_diff", "form_sa_diff", "form_tf_diff", "form_ta_diff",
             "form_pts_diff", "form_sot_share_diff"]

# kind -> (probability models, use elo, extra numeric columns, use market)
KINDS = {
    "elo": ([], True, [], False),
    "model_v1": (["dc"], True, [], False),
    "blend_v1": (["dc"], True, [], True),
    "model": (["gs", "sh"], True, [], False),
    "ensemble": (PROB_MODELS_ALL, True, RATING_COLS + FORM_COLS, False),
    "ensemble_market": (PROB_MODELS_ALL, True, RATING_COLS + FORM_COLS, True),
}


def features(df: pd.DataFrame, kind: str) -> np.ndarray:
    probs, use_elo, extra, use_mkt = KINDS[kind]
    cols = [np.log(df[[f"{m}_{k}" for k in "HDA"]].clip(EPS).to_numpy()) for m in probs]
    if use_elo:
        cols.append(df[["elo_diff"]].to_numpy() / 100.0)
    if extra:
        cols.append(df[extra].to_numpy(float))
    if use_mkt:
        cols.append(np.log(df[[f"mkt_{k}" for k in "HDA"]].clip(EPS).to_numpy()))
    return np.hstack(cols)


class Blender:
    def __init__(self, kind: str = "model", alpha: float = 1e-3):
        assert kind in KINDS
        self.kind = kind
        # many correlated inputs in the ensemble, so standardise and regularise a bit more
        reg = alpha if kind in {"elo", "model", "model_v1", "blend_v1"} else 1e-2
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(alpha=reg, max_iter=5000))

    def fit(self, df: pd.DataFrame) -> "Blender":
        self.lr.fit(features(df, self.kind), df["result"].to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(features(df, self.kind))


class AnchoredBlender:
    """Start from the sharp market's fair odds and let our ratings nudge them.

    log p = log p_market + correction, where the correction is a softmax regression on how far each rating
    disagrees with the market, with a ridge penalty that pulls it towards zero. With no evidence it returns
    the market unchanged, so it cannot drift far from the best single forecast (Blender re-learns the market
    from scratch, and was slightly worse than the market because of it).
    """
    MODELS = ["gs", "sh"]

    def __init__(self, ridge: float = 1000.0):
        self.ridge = ridge

    @staticmethod
    def _log(df, prefix):
        return np.log(df[[f"{prefix}_{k}" for k in "HDA"]].clip(EPS).to_numpy(float))

    def _features(self, df):
        mkt = self._log(df, "mkt")
        cols = []
        for m in self.MODELS:
            d = self._log(df, m) - mkt
            cols += [d[:, 0] - d[:, 2], d[:, 1] - (d[:, 0] + d[:, 2]) / 2]  # home v away, draw v no draw
        return mkt, np.column_stack(cols)

    def fit(self, df: pd.DataFrame) -> "AnchoredBlender":
        mkt, x = self._features(df)
        self.mean, self.sd = x.mean(0), x.std(0) + 1e-9
        x = np.column_stack([(x - self.mean) / self.sd, np.ones(len(x))])
        y = np.eye(3)[df["result"].to_numpy(int)]

        def loss(w):
            w = w.reshape(-1, 3)
            lp = log_softmax(mkt + x @ w, axis=1)
            return -(lp * y).sum() + self.ridge * (w ** 2).sum(), (x.T @ (np.exp(lp) - y) + 2 * self.ridge * w).ravel()

        self.w = minimize(loss, np.zeros(x.shape[1] * 3), jac=True, method="L-BFGS-B").x.reshape(-1, 3)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        mkt, x = self._features(df)
        x = np.column_stack([(x - self.mean) / self.sd, np.ones(len(x))])
        return np.exp(log_softmax(mkt + x @ self.w, axis=1))


def make_blender(kind: str):
    """market_blend is what the app shows; the other kinds are for predictions without odds and for comparison."""
    return AnchoredBlender() if kind == "market_blend" else Blender(kind)

"""Blend model components (and optionally the market) with a calibrated multinomial logistic model.

Taking logs of each component's probabilities and fitting a multinomial logistic
regression is a log-linear opinion pool: it learns how much to trust each source
and recalibrates in one step. It is always trained on earlier, out-of-sample rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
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
    "model": (["dc"], True, [], False),
    "market_blend": (["dc"], True, [], True),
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
        reg = alpha if kind in {"elo", "model", "market_blend"} else 1e-2
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(alpha=reg, max_iter=5000))

    def fit(self, df: pd.DataFrame) -> "Blender":
        self.lr.fit(features(df, self.kind), df["result"].to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(features(df, self.kind))

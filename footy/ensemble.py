"""Extra models and features for the ensemble, all computed walk-forward (no look-ahead).

Goal models (from the open-source penaltyblog library, time-weighted like our Dixon-Coles):
  bivariate Poisson, negative binomial, Weibull count + copula
Team ratings (penaltyblog): Massey (rating, offence, defence), Colley, pi-ratings
Form features (idea from mhaythornthwaite/Football_Prediction_Project, MIT): exponentially
weighted shots, shots on target, goals and points for each team over recent matches.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

XI = 0.0019
WINDOW_DAYS = 1100
GOAL_MODELS = {"bp": "BivariatePoissonGoalModel", "nb": "NegativeBinomialGoalModel", "wb": "WeibullCopulaGoalsModel"}
REFIT_EVERY = {"bp": 2, "nb": 1, "wb": 6}  # weeks between refits (Weibull is slow)


def _fit_goal_model(name, hist, as_of):
    import penaltyblog as pb
    w = pb.models.dixon_coles_weights(hist.date, XI, base_date=as_of)
    cls = getattr(pb.models, GOAL_MODELS[name])
    m = cls(hist.hg.to_numpy(), hist.ag.to_numpy(), hist.home.to_numpy(), hist.away.to_numpy(), weights=w)
    m.fit()
    return m


def _goal_probs(model, home, away):
    try:
        g = model.predict(home, away)
    except Exception:  # noqa: BLE001  (unseen team, e.g. just promoted)
        return [np.nan] * 4
    h, d, a = g.home_draw_away
    return [h, d, a, g.totals(2.5)[2]]


def _ratings(hist):
    import penaltyblog as pb
    out = {}
    if len(hist) < 20:
        return out
    mas = pb.ratings.Massey(hist.hg, hist.ag, hist.home, hist.away).get_ratings().set_index("team")
    col = pb.ratings.Colley(hist.hg, hist.ag, hist.home, hist.away).get_ratings().set_index("team")
    for t in mas.index:
        out[t] = (mas.loc[t, "rating"], mas.loc[t, "offence"], mas.loc[t, "defence"], col.loc[t, "rating"])
    return out


def league_features(lg_df: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Walk-forward features for one league. lg_df: that league's matches, date-sorted."""
    warnings.filterwarnings("ignore")
    import penaltyblog as pb

    lg_df = lg_df.sort_values("date")
    rows = {}
    models = {}
    pi = pb.ratings.PiRatingSystem()
    pi_done = 0
    target = lg_df[lg_df.date >= start]
    for wk_i, (_, wk) in enumerate(target.groupby(target.date.dt.to_period("W-MON"))):
        as_of = wk.date.min()
        hist = lg_df[(lg_df.date < as_of) & (lg_df.date >= as_of - pd.Timedelta(days=WINDOW_DAYS))]
        for name in GOAL_MODELS:
            if name not in models or wk_i % REFIT_EVERY[name] == 0:
                try:
                    models[name] = _fit_goal_model(name, hist, as_of)
                except Exception:  # noqa: BLE001
                    models.pop(name, None)
        # ratings use the last ~season of results so they track current strength
        rat = _ratings(hist[hist.date >= as_of - pd.Timedelta(days=365)])
        # pi-ratings: sequential, update with everything played before this week
        past = lg_df[lg_df.date < as_of]
        for r in past.iloc[pi_done:].itertuples():
            pi.update_ratings(r.home, r.away, int(r.hg - r.ag), r.date)
        pi_done = len(past)
        for idx, r in wk.iterrows():
            f = {}
            for name in GOAL_MODELS:
                vals = _goal_probs(models[name], r.home, r.away) if name in models else [np.nan] * 4
                f.update({f"{name}_H": vals[0], f"{name}_D": vals[1], f"{name}_A": vals[2], f"{name}_o25": vals[3]})
            rh, ra = rat.get(r.home), rat.get(r.away)
            if rh and ra:
                f.update({"massey_diff": rh[0] - ra[0], "massey_off_diff": rh[1] - ra[1],
                          "massey_def_diff": rh[2] - ra[2], "colley_diff": rh[3] - ra[3]})
            f["pi_gd"] = pi.expected_goal_difference(r.home, r.away)
            rows[idx] = f
    return pd.DataFrame.from_dict(rows, orient="index")


def form_features(df: pd.DataFrame, halflife: int = 6) -> pd.DataFrame:
    """Exponentially weighted pre-match averages per team (shift(1) so the match itself is excluded)."""
    home = pd.DataFrame({"idx": df.index, "date": df.date, "team": df.home, "side": "h",
                         "gf": df.hg, "ga": df.ag, "sf": df.hs, "sa": df.as_, "tf": df.hst, "ta": df.ast,
                         "pts": np.select([df.hg > df.ag, df.hg == df.ag], [3, 1], 0)})
    away = pd.DataFrame({"idx": df.index, "date": df.date, "team": df.away, "side": "a",
                         "gf": df.ag, "ga": df.hg, "sf": df.as_, "sa": df.hs, "tf": df.ast, "ta": df.hst,
                         "pts": np.select([df.ag > df.hg, df.hg == df.ag], [3, 1], 0)})
    long = pd.concat([home, away]).sort_values(["team", "date", "side"])
    stats = ["gf", "ga", "sf", "sa", "tf", "ta", "pts"]
    ew = long.groupby("team")[stats].transform(lambda s: s.shift(1).ewm(halflife=halflife, min_periods=3).mean())
    long[[f"f_{c}" for c in stats]] = ew
    h = long[long.side == "h"].set_index("idx")
    a = long[long.side == "a"].set_index("idx")
    out = pd.DataFrame(index=df.index)
    for c in stats:
        out[f"form_{c}_diff"] = h[f"f_{c}"] - a[f"f_{c}"]
    # shots-on-target share is a decent free proxy for chance quality
    h_share = h.f_tf / (h.f_tf + h.f_ta)
    a_share = a.f_tf / (a.f_tf + a.f_ta)
    out["form_sot_share_diff"] = h_share - a_share
    return out


def build_features(df: pd.DataFrame, start: pd.Timestamp, workers: int | None = None) -> pd.DataFrame:
    leagues = [g for _, g in df.groupby("league")]
    import os
    workers = workers or min(len(leagues), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(league_features, leagues, [start] * len(leagues)))
    feats = pd.concat(parts)
    return feats.join(form_features(df), how="left")


PROB_MODELS = ["dc", "bp", "nb", "wb"]
RATING_COLS = ["massey_diff", "massey_off_diff", "massey_def_diff", "colley_diff", "pi_gd"]
FORM_COLS = ["form_gf_diff", "form_ga_diff", "form_sf_diff", "form_sa_diff", "form_tf_diff", "form_ta_diff",
             "form_pts_diff", "form_sot_share_diff"]


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Unseen teams: fall back to Dixon-Coles probabilities; neutral (0) for ratings/form."""
    df = df.copy()
    for m in PROB_MODELS[1:]:
        for k in "HDA":
            df[f"{m}_{k}"] = df[f"{m}_{k}"].fillna(df[f"dc_{k}"])
        df[f"{m}_o25"] = df[f"{m}_o25"].fillna(df["dc_over25"])
    for c in RATING_COLS + FORM_COLS:
        df[c] = df[c].fillna(0.0)
    return df

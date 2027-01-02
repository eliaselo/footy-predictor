"""Walk-forward backtest. Every prediction uses only data available before kick-off."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import corners, dixon_coles as dc
from .blend import make_blender
from .data import DATA_DIR, load_feeders
from .elo import pre_match_diffs
from .ratings import LeagueRatings, predict as predict_ratings, with_feeders
from .metrics import brier, log_loss, rps
from .odds import shin

OOS_PATH = DATA_DIR / "oos_predictions.csv"


def oos_ready() -> bool:
    """True if the saved training file exists and has the columns the current model needs."""
    return OOS_PATH.exists() and {"gs_H", "sh_H", "sh_over25", "mkt_O", "hthg", "cr_total"} <= set(pd.read_csv(OOS_PATH, nrows=0).columns)


def dc_walk_forward(df: pd.DataFrame, pool: pd.DataFrame, warmup_seasons: int = 1, **dc_kw) -> pd.DataFrame:
    """Refit every rating once per league per week on data before that week; predict that week.

    df: the matches to predict. pool: df plus second divisions, for the goals and shots ratings.
    """
    seasons = sorted(df.season.unique())
    start = df[df.season == seasons[warmup_seasons]].date.min()
    rows = []
    for lg, g in df.groupby("league"):
        g = g[g.date >= start]
        ratings = LeagueRatings(pool, lg)
        weeks = g.date.dt.to_period("W-MON")
        for _, wk in g.groupby(weeks):
            params = dc.fit(df[df.league == lg], as_of=wk.date.min(), **dc_kw)
            extra = ratings.fit(wk.date.min())
            for idx, r in wk.iterrows():
                rows.append({"idx": idx, **dc.predict(params, r.home, r.away), **predict_ratings(extra, r.home, r.away)})
    return pd.DataFrame(rows).set_index("idx")


def build_oos(df: pd.DataFrame, feeders: pd.DataFrame | None = None, **dc_kw) -> pd.DataFrame:
    """feeders: second-division results (loaded from disk if not given)."""
    pool = with_feeders(df, load_feeders() if feeders is None else feeders)
    df = df.copy()
    df["elo_diff"] = pre_match_diffs(df)  # top divisions only: a shared Elo pool tested worse
    df = df.join(corners.rates(df))
    preds = dc_walk_forward(df, pool, **dc_kw)
    out = df.join(preds, how="inner")
    for col in ("open", "close"):
        fair = shin(out[[f"{col}_{k}" for k in "HDA"]].to_numpy())
        for i, k in enumerate("HDA"):
            out[f"{'mkt' if col == 'open' else 'close'}_{k}"] = fair[:, i]
        out[f"{'mkt' if col == 'open' else 'close'}_O"] = shin(out[[f"{col}_O", f"{col}_U"]].to_numpy())[:, 0]
    return out


def add_blends(oos: pd.DataFrame, min_train_seasons: int = 1,
               kinds=("elo", "model", "market_blend")) -> pd.DataFrame:
    """For each season, fit blenders on all earlier seasons' out-of-sample rows, predict that season."""
    oos = oos.dropna(subset=[f"mkt_{k}" for k in "HDA"]).copy()
    seasons = sorted(oos.season.unique())
    for kind in kinds:
        for k in "HDA":
            oos[f"{kind}_{k}"] = np.nan
        for i, s in enumerate(seasons):
            if i < min_train_seasons:
                continue
            train = oos[oos.season.isin(seasons[:i])]
            test = oos.season == s
            p = make_blender(kind).fit(train).predict(oos[test])
            for j, k in enumerate("HDA"):
                oos.loc[test, f"{kind}_{k}"] = p[:, j]
    return oos.dropna(subset=[f"{kinds[-1]}_H"])


SCORE_ROWS = [("Elo only", "elo"), ("Dixon-Coles (raw)", "dc"), ("Bivariate Poisson (raw)", "bp"),
              ("Negative binomial (raw)", "nb"), ("Weibull copula (raw)", "wb"),
              ("Model v1: DC+Elo blend", "model_v1"), ("Model v3: goals + shots + Elo", "model"), ("Model v2: full ensemble", "ensemble"),
              ("Market (opening, Shin)", "mkt"), ("Model v1 + market", "blend_v1"), ("Market, nudged by model v3 (app)", "market_blend"),
              ("Model v2 + market", "ensemble_market"), ("Market (closing, Shin)", "close")]


def score_table(ev: pd.DataFrame) -> pd.DataFrame:
    y = ev.result.to_numpy()
    rows = {}
    for name, pre in SCORE_ROWS:
        if f"{pre}_H" not in ev.columns:
            continue
        p = ev[[f"{pre}_{k}" for k in "HDA"]].to_numpy()
        p = p / p.sum(1, keepdims=True)
        rows[name] = {"log_loss": log_loss(p, y), "brier": brier(p, y), "rps": rps(p, y)}
    return pd.DataFrame(rows).T


def kelly_fraction(p: float, odds: float) -> float:
    b = odds - 1
    return max(0.0, (p * odds - 1) / b)


def simulate_bets(ev: pd.DataFrame, prob_prefix: str, price: str = "b365", min_edge: float = 0.03,
                  kelly_mult: float = 0.25, max_stake: float = 0.02, max_odds: float = 8.0,
                  min_market_edge: float | None = None) -> pd.DataFrame:
    """Value bets: back outcome k when p_model * price - 1 >= min_edge.

    Stake = kelly_mult * Kelly fraction, capped at max_stake, as a fraction of a fixed 100-unit bankroll
    (non-compounding so results are easy to read). At most one bet per match (the biggest edge).
    min_market_edge: if set, the price must also beat the sharp opening fair odds (mkt_k) by this much.
    """
    bets = []
    for idx, r in ev.iterrows():
        best = None
        for j, k in enumerate("HDA"):
            p = r[f"{prob_prefix}_{k}"]
            o = r[f"{price}_{k}"]
            if not (np.isfinite(o) and np.isfinite(p)) or o > max_odds:
                continue
            if min_market_edge is not None and not r[f"mkt_{k}"] * o - 1 >= min_market_edge:
                continue
            edge = p * o - 1
            if edge >= min_edge and (best is None or edge > best[2]):
                best = (k, j, edge, p, o)
        if best is None:
            continue
        k, j, edge, p, o = best
        stake = 100 * min(max_stake, kelly_mult * kelly_fraction(p, o))
        won = r.result == j
        close_p = r[f"close_{k}"]
        bets.append({"date": r.date, "league": r.league, "season": r.season, "match": f"{r.home} v {r.away}",
                     "pick": k, "p": p, "odds": o, "edge": edge, "stake": stake,
                     "pnl": stake * (o - 1) if won else -stake, "won": won,
                     "clv": o * close_p - 1 if np.isfinite(close_p) else np.nan})
    return pd.DataFrame(bets)


def bet_summary(bets: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    if bets.empty:
        return {"bets": 0}
    roi = bets.pnl.sum() / bets.stake.sum()
    rng = np.random.default_rng(seed)
    pnl, st = bets.pnl.to_numpy(), bets.stake.to_numpy()
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(bets), len(bets))
        boots.append(pnl[i].sum() / st[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"bets": len(bets), "staked": round(st.sum(), 1), "profit": round(pnl.sum(), 1),
            "roi": round(roi, 4), "roi_95ci": (round(lo, 4), round(hi, 4)),
            "hit_rate": round(bets.won.mean(), 3), "avg_odds": round(bets.odds.mean(), 2),
            "avg_clv": round(bets.clv.mean(), 4), "pct_beat_close": round((bets.clv > 0).mean(), 3)}

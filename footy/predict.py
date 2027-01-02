"""Predict upcoming fixtures and flag value bets."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bets, corners, dixon_coles as dc
from .backtest import kelly_fraction
from .blend import make_blender
from .data import load_feeders
from .elo import Elo
from .markets import SideMarkets
from .odds import shin
from .ratings import LeagueRatings, predict as predict_ratings, with_feeders


def predict_fixtures(results: pd.DataFrame, fixtures: pd.DataFrame, oos: pd.DataFrame,
                     bankroll: float = 1000.0, min_edge: float = 0.03, kelly_mult: float = 0.25,
                     max_stake: float = 0.02, min_market_edge: float | None = 0.0,
                     feeders: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fit on everything up to now, predict fixtures, return one row per fixture with any value pick.

    feeders: second-division results (loaded from disk if not given), used to rate promoted teams.
    oos: out-of-sample backtest rows used to train the blenders (so blend weights are honest).
    min_market_edge: a pick also needs the price to beat the sharp market's own fair odds by this much
      (two sources must agree). In the walk-forward backtest this roughly doubled closing-line value per
      bet in every season (see reports/review_2026-12-16.md). None switches the check off.
    """
    if not {"sh_over25", "mkt_O", "hthg", "cr_total"} <= set(oos.columns):
        raise SystemExit("The prediction model was upgraded. Retrain it first: tap 'Retrain model' on the Update page, "
                         "or run `python -m footy backtest`.")
    pool = with_feeders(results, load_feeders() if feeders is None else feeders)
    elo = Elo()
    for r in results.itertuples():
        elo.update(r.home, r.away, r.hg, r.ag, r.season)
    current_season = results.season.max()

    fx = fixtures.copy()
    rows = []
    for lg, g in fx.groupby("league"):
        params = dc.fit(results[results.league == lg], as_of=g.date.min())
        extra = LeagueRatings(pool, lg).fit(g.date.min())
        for idx, r in g.iterrows():
            for t in (r.home, r.away):
                elo._maybe_regress(t, current_season)
            rows.append({"idx": idx, **dc.predict(params, r.home, r.away), **predict_ratings(extra, r.home, r.away),
                         "elo_diff": elo.diff(r.home, r.away)})
    fx = fx.join(pd.DataFrame(rows).set_index("idx")).join(corners.fixture_rates(results, fx))

    fair = shin(fx[[f"open_{k}" for k in "HDA"]].to_numpy())
    for i, k in enumerate("HDA"):
        fx[f"mkt_{k}"] = fair[:, i]

    fx["mkt_O"] = shin(fx[["open_O", "open_U"]].to_numpy())[:, 0] if "open_O" in fx else np.nan

    train = oos.dropna(subset=[f"mkt_{k}" for k in "HDA"])
    model = make_blender("model").fit(train)
    blend = make_blender("market_blend").fit(train)
    pm = model.predict(fx)
    has_mkt = fx[[f"mkt_{k}" for k in "HDA"]].notna().all(axis=1).to_numpy()
    pb = np.full_like(pm, np.nan)
    if has_mkt.any():
        pb[has_mkt] = blend.predict(fx[has_mkt])
    for i, k in enumerate("HDA"):
        fx[f"model_{k}"] = pm[:, i]
        fx[f"blend_{k}"] = pb[:, i]
    shown = np.where(np.isnan(pb), pm, pb)
    fx["bets"] = bets.cards(shown, fair, SideMarkets().fit(oos).predict(fx, shown))

    picks = []
    for _, r in fx.iterrows():
        best = None
        for k in "HDA":
            p = r[f"blend_{k}"]
            o = r[f"max_{k}"]
            if np.isfinite(p) and np.isfinite(o) and o <= 8:
                if min_market_edge is not None and not r[f"mkt_{k}"] * o - 1 >= min_market_edge:
                    continue
                edge = p * o - 1
                if edge >= min_edge and (best is None or edge > best[1]):
                    best = (k, edge, p, o)
        if best:
            k, edge, p, o = best
            stake = bankroll * min(max_stake, kelly_mult * kelly_fraction(p, o))
            picks.append({"pick": k, "edge": edge, "best_odds": o, "stake": round(stake, 2)})
        else:
            picks.append({"pick": "", "edge": np.nan, "best_odds": np.nan, "stake": 0.0})
    fx = pd.concat([fx.reset_index(drop=True), pd.DataFrame(picks)], axis=1)
    return fx


def is_value(price: float, fair: float, sharp_fair: float, min_edge: float, min_market_edge: float = 0.0) -> bool:
    """The live-pick rule for any bookmaker's price: it beats our fair odds by min_edge AND the sharp market's
    own fair odds by min_market_edge. A missing sharp price (NaN) counts as not confirmed."""
    return bool(price / fair - 1 >= min_edge and price / sharp_fair - 1 >= min_market_edge)


def fair_odds_for(p: np.ndarray) -> np.ndarray:
    return 1 / np.clip(p, 1e-9, 1)

"""Team strength from goals and from shots, with each league's second division included.

Two Dixon-Coles style fits per league (chosen on 2019-2023, checked on unseen 2024-2026,
see reports/research_2026-12-26.md):
  gs  goals, long memory (half-life about 2 years): how good a team is underneath
  sh  shots turned into expected goals, short memory (half-life about 6 months): how well it is playing now
Goals are rare and lucky; shots are plentiful, so they show form with less noise.
"""
from __future__ import annotations

import pandas as pd

from . import dixon_coles as dc
from .data import FEEDERS

XG_ON_TARGET, XG_OFF_TARGET = 0.22, 0.07  # rough goal value of a shot on / off target
RATINGS = {"gs": {"xi": 0.001}, "sh": {"xi": 0.004}}


def with_feeders(results: pd.DataFrame, feeders: pd.DataFrame | None) -> pd.DataFrame:
    """Top-division and second-division matches together, date-sorted."""
    if feeders is None or feeders.empty:
        return results
    return pd.concat([results, feeders]).sort_values(["date", "league", "home"]).reset_index(drop=True)


def shot_goals(m: pd.DataFrame) -> pd.DataFrame:
    """Copy of m with goals replaced by goals expected from shots (real goals where shots are missing)."""
    out = m.copy()
    for goals, shots, on in (("hg", "hs", "hst"), ("ag", "as_", "ast")):
        xg = XG_ON_TARGET * m[on] + XG_OFF_TARGET * (m[shots] - m[on])
        out[goals] = xg.fillna(m[goals]).clip(lower=0.05)
    return out


class LeagueRatings:
    """Fits both ratings for one league; pool = matches from with_feeders()."""

    def __init__(self, pool: pd.DataFrame, league: str):
        goals = pool[pool.league.isin([league, FEEDERS.get(league)])]
        self.targets = {"gs": goals, "sh": shot_goals(goals)}

    def fit(self, as_of: pd.Timestamp) -> dict[str, dc.DCParams]:
        return {name: dc.fit(self.targets[name], as_of=as_of, **kw) for name, kw in RATINGS.items()}


def predict(params: dict[str, dc.DCParams], home: str, away: str) -> dict:
    out = {}
    for name, p in params.items():
        r = dc.predict(p, home, away)
        out.update({f"{name}_{k}": r[f"dc_{k}"] for k in "HDA"})
        out[f"{name}_over25"] = r["dc_over25"]
    return out

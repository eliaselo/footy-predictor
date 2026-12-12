"""Goal-difference Elo ratings, updated match by match (no look-ahead)."""
from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

K = 20.0
HOME_ADV = 60.0
SEASON_REGRESS = 0.8  # keep 80% of distance from 1500 between seasons
NEW_TEAM = 1440.0     # promoted / unseen teams start below average


class Elo:
    def __init__(self):
        self.r: dict[str, float] = defaultdict(lambda: NEW_TEAM)
        self.season: dict[str, str] = {}

    def _maybe_regress(self, team: str, season: str):
        if team in self.season and self.season[team] != season:
            self.r[team] = 1500 + SEASON_REGRESS * (self.r[team] - 1500)
        self.season[team] = season

    def diff(self, home: str, away: str) -> float:
        """Home rating advantage in Elo points, including home advantage."""
        return self.r[home] + HOME_ADV - self.r[away]

    def update(self, home, away, hg, ag, season):
        self._maybe_regress(home, season)
        self._maybe_regress(away, season)
        d = self.diff(home, away)
        exp_h = 1 / (1 + 10 ** (-d / 400))
        s = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        gd = abs(hg - ag)
        mult = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        delta = K * mult * (s - exp_h)
        self.r[home] += delta
        self.r[away] -= delta


def pre_match_diffs(matches: pd.DataFrame) -> pd.Series:
    """Elo difference for each match using only earlier results. Matches must be date-sorted."""
    elo = Elo()
    out = []
    for row in matches.itertuples():
        elo._maybe_regress(row.home, row.season)
        elo._maybe_regress(row.away, row.season)
        out.append(elo.diff(row.home, row.away))
        elo.update(row.home, row.away, row.hg, row.ag, row.season)
    return pd.Series(out, index=matches.index, name="elo_diff")


def ratings_after(matches: pd.DataFrame) -> Elo:
    elo = Elo()
    for row in matches.itertuples():
        elo.update(row.home, row.away, row.hg, row.ag, row.season)
    return elo

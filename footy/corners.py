"""Corner chances: how many in the match, and which team takes more.

Two inputs. Team rates: how many corners each side has recently won and given away, compared with its league's
average, older matches counting less. The market: a strong favourite attacks more, and a match expected to have goals
tends to have slightly more corners. A regression trained only on earlier matches weighs them.

The total follows a negative binomial (a Poisson that allows extra spread). Each corner then goes to the home side
with a chance that varies a little from match to match (beta-binomial).
Settings were chosen on 2019-2023 and checked on 2023-2026. Accuracy on unseen seasons: reports/markets.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import betabinom, nbinom
from sklearn.linear_model import PoissonRegressor

HALF_LIFE, PRIOR = 240, 5   # days; matches' worth of league average mixed into every team's rate
LINES = (7.5, 8.5, 9.5, 10.5, 11.5, 12.5)
FEATURES = ["cr_league", "cr_total", "cr_share"]
MAX = 40                    # the most corners considered in one match


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def rates(matches: pd.DataFrame) -> pd.DataFrame:
    """FEATURES for every row, using only earlier days. Rows without corners (fixtures) get rates but don't change them.

    cr_league: log of the league's usual total. cr_total: log of this match's expected total over that.
    cr_share: log-odds of a corner being the home side's.
    """
    out = pd.DataFrame(np.nan, index=matches.index, columns=FEATURES)
    if "hc" not in matches or matches[["hc", "ac"]].dropna().empty:
        return out
    got = {}
    for _, g in matches.groupby("league"):
        known = g.sort_values("date")[["hc", "ac"]].dropna().head(200)
        if known.empty:
            continue
        mh, ma = known.mean()  # starting point only; it then follows the league
        teams: dict[str, tuple] = {}  # name -> (corners won, corners given away, matches, last day), all faded

        def now(t, day):
            w, l, n, last = teams.get(t, (0.0, 0.0, 0.0, day))
            f = 0.5 ** ((day - last).days / HALF_LIFE)
            return w * f, l * f, n * f

        for day, today in g.groupby("date"):
            rows = list(zip(today.index, today.home, today.away, today.hc, today.ac))
            for i, h, a, _, _ in rows:
                (hw, hl, hn), (aw, al, an) = now(h, day), now(a, day)
                eh = mh * (hw + PRIOR) / (hn + PRIOR) * (al + PRIOR) / (an + PRIOR)
                ea = ma * (aw + PRIOR) / (an + PRIOR) * (hl + PRIOR) / (hn + PRIOR)
                got[i] = np.log(mh + ma), np.log((eh + ea) / (mh + ma)), np.log(eh / ea)
            for _, h, a, hc, ac in rows:
                if not (np.isfinite(hc) and np.isfinite(ac)):
                    continue
                for t, won, lost in ((h, hc / mh, ac / ma), (a, ac / ma, hc / mh)):
                    w, l, n = now(t, day)
                    teams[t] = w + won, l + lost, n + 1, day
                mh += 0.003 * (hc - mh)
                ma += 0.003 * (ac - ma)
    got = pd.DataFrame.from_dict(got, orient="index", columns=FEATURES)
    out.loc[got.index] = got
    return out


def fixture_rates(results: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """FEATURES for matches not played yet."""
    cols = ["league", "date", "home", "away", "hc", "ac"]
    new = fixtures.reindex(columns=cols)
    new[["hc", "ac"]] = np.nan
    both = pd.concat([results.reindex(columns=cols), new], ignore_index=True)
    return rates(both).tail(len(fixtures)).set_axis(fixtures.index)


class CornerModel:
    """Learns from past out-of-sample rows (backtest.build_oos), then prices corner bets for new matches."""

    @staticmethod
    def _x(df, p, over):
        lead = _logit(p[:, 0]) - _logit(p[:, 2])
        total = np.column_stack([df.cr_league, df.cr_total, lead, np.abs(lead), _logit(over)])
        return total.astype(float), np.column_stack([np.ones(len(df)), df.cr_share, lead]).astype(float)

    def fit(self, oos: pd.DataFrame) -> "CornerModel":
        need = [*FEATURES, "hc", "ac", "mkt_H", "mkt_D", "mkt_A", "mkt_O"]
        t = oos.reindex(columns=need).astype(float).dropna()
        self.ready = len(t) >= 200
        if not self.ready:
            return self
        x, z = self._x(t, t[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(), t.mkt_O)
        hc, n = t.hc.to_numpy(), (t.hc + t.ac).to_numpy()
        self.total = PoissonRegressor(alpha=1e-6, max_iter=1000).fit(x, n)
        mu = self.total.predict(x)
        self.spread = float(minimize_scalar(lambda s: -nbinom.logpmf(n, 1 / s, 1 / (1 + s * mu)).sum(),
                                            bounds=(1e-4, 0.3), method="bounded").x)

        def loss(w):
            q, k = 1 / (1 + np.exp(-z @ w[:3])), np.exp(w[3])
            return -betabinom.logpmf(hc, n, q * k, (1 - q) * k).mean()

        self.share = minimize(loss, [0.0, 0.5, 0.1, 3.0], method="L-BFGS-B",
                              bounds=[(-2, 2), (-3, 3), (-2, 2), (0, 7)]).x
        return self

    def predict(self, df: pd.DataFrame, p: np.ndarray, over25: np.ndarray) -> dict[str, np.ndarray]:
        """Bet code -> chance per match; empty if there is no corner history to learn from.

        p: the home/draw/away chances shown for each match. over25: chance of 3 or more goals."""
        if not self.ready or df.reindex(columns=FEATURES).isna().any(axis=None):
            return {}
        x, z = self._x(df, p, over25)
        mu, s = self.total.predict(x)[:, None], self.spread
        n = np.arange(MAX + 1)
        pn = nbinom.pmf(n, 1 / s, 1 / (1 + s * mu))
        pn /= pn.sum(1, keepdims=True)
        out = {}
        for line in LINES:
            out[f"CRO{line}"] = pn[:, n > line].sum(1)
            out[f"CRU{line}"] = 1 - out[f"CRO{line}"]
        q, k = 1 / (1 + np.exp(-z @ self.share[:3]))[:, None], np.exp(self.share[3])
        a, b = q * k, (1 - q) * k
        fewer = (n + 1) // 2 - 1  # home takes at most this many of n: away took more
        away = (pn * np.where(n > 0, betabinom.cdf(fewer, n, a, b), 0)).sum(1)
        level = (pn * np.where(n % 2 == 0, betabinom.pmf(n // 2, n, a, b), 0)).sum(1)
        return {**out, "CR1": 1 - away - level, "CRX": level, "CR2": away}

"""Time-weighted Dixon-Coles model.

Goals ~ Poisson with log(lambda_home) = mu + home_adv + att[h] - def[a]
                      log(lambda_away) = mu + att[a] - def[h]
Matches are weighted by exp(-xi * days_ago) so recent form counts more.
A small ridge penalty shrinks ratings to the league average, which keeps
promoted teams with little data sensible. The Dixon-Coles rho correction for
low scores (0-0, 1-0, 0-1, 1-1) is then fitted given the Poisson rates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

MAX_GOALS = 10


@dataclass
class DCParams:
    teams: dict[str, int]
    mu: float
    home: float
    att: np.ndarray
    dfn: np.ndarray
    rho: float

    def rates(self, home: str, away: str) -> tuple[float, float]:
        # Unknown (e.g. newly promoted with no history) teams get a below-average prior.
        ah, dh = self._team(home)
        aa, da = self._team(away)
        lh = np.exp(self.mu + self.home + ah - da)
        la = np.exp(self.mu + aa - dh)
        return float(lh), float(la)

    def _team(self, t: str) -> tuple[float, float]:
        if t in self.teams:
            i = self.teams[t]
            return self.att[i], self.dfn[i]
        return -0.25, -0.20


def tau(x, y, lh, la, rho):
    t = np.ones_like(lh, dtype=float)
    t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


def fit(matches: pd.DataFrame, as_of: pd.Timestamp, xi: float = 0.0019, window_days: int = 1100,
        ridge: float = 1.0) -> DCParams:
    m = matches[(matches.date < as_of) & (matches.date >= as_of - pd.Timedelta(days=window_days))]
    teams = sorted(set(m.home) | set(m.away))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    h = m.home.map(idx).to_numpy()
    a = m.away.map(idx).to_numpy()
    hg = m.hg.to_numpy(float)
    ag = m.ag.to_numpy(float)
    w = np.exp(-xi * (as_of - m.date).dt.days.to_numpy(float))

    def nll(theta):
        mu, home = theta[0], theta[1]
        att, dfn = theta[2:2 + n], theta[2 + n:]
        llh = mu + home + att[h] - dfn[a]
        lla = mu + att[a] - dfn[h]
        lh, la = np.exp(llh), np.exp(lla)
        f = -np.sum(w * (hg * llh - lh + ag * lla - la)) + ridge * (att @ att + dfn @ dfn)
        rh = w * (hg - lh)  # d loglik / d llh
        ra = w * (ag - la)
        g = np.empty_like(theta)
        g[0] = -(rh.sum() + ra.sum())
        g[1] = -rh.sum()
        g_att = -(np.bincount(h, rh, n) + np.bincount(a, ra, n)) + 2 * ridge * att
        g_def = (np.bincount(a, rh, n) + np.bincount(h, ra, n)) + 2 * ridge * dfn
        g[2:2 + n] = g_att
        g[2 + n:] = g_def
        return f, g

    theta0 = np.zeros(2 + 2 * n)
    theta0[0] = np.log(max(ag.mean(), 0.5))
    theta0[1] = 0.2
    res = minimize(nll, theta0, jac=True, method="L-BFGS-B")
    th = res.x
    mu, home, att, dfn = th[0], th[1], th[2:2 + n], th[2 + n:]
    lh = np.exp(mu + home + att[h] - dfn[a])
    la = np.exp(mu + att[a] - dfn[h])

    def rho_nll(r):
        t = tau(hg, ag, lh, la, r)
        if np.any(t <= 0):
            return 1e12
        return -np.sum(w * np.log(t))

    rho = minimize_scalar(rho_nll, bounds=(-0.2, 0.2), method="bounded").x
    return DCParams(idx, mu, home, att, dfn, float(rho))


def score_matrix(lh: float, la: float, rho: float) -> np.ndarray:
    g = np.arange(MAX_GOALS + 1)
    mat = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    mat[0, 0] *= 1 - lh * la * rho
    mat[0, 1] *= 1 + lh * rho
    mat[1, 0] *= 1 + la * rho
    mat[1, 1] *= 1 - rho
    return mat / mat.sum()


def predict(params: DCParams, home: str, away: str) -> dict:
    lh, la = params.rates(home, away)
    mat = score_matrix(lh, la, params.rho)
    tot = np.add.outer(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1))
    return {
        "dc_H": float(np.tril(mat, -1).sum()),
        "dc_D": float(np.trace(mat)),
        "dc_A": float(np.triu(mat, 1).sum()),
        "dc_over25": float(mat[tot > 2.5].sum()),
        "dc_btts": float(mat[1:, 1:].sum()),
        "xg_home": lh,
        "xg_away": la,
    }

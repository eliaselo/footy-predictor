"""Goals, half-time and side-market chances, all read from one scoreline table per match.

The app's home/draw/away chances already start from the sharp market. Here we find the expected goals that
reproduce those three numbers and the sharp over/under 2.5 line, build the table of every scoreline from them,
and add up its cells. So every number on a match agrees with every other one: double chance home-or-draw is
exactly home plus draw, both teams to score comes from the same scorelines as over 2.5, and so on.

Half time uses the same expected goals times the share of goals scored before the break, learned from past seasons.
Bets that need both halves (half-time/full-time, win either half) come from one bigger table, chance of every half-time
score together with every full-time score, which adds up to both of the tables above.
Accuracy on unseen seasons: reports/markets.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from sklearn.linear_model import LogisticRegression

from .corners import CornerModel
from .dixon_coles import tau

N = 11  # 0..10 goals each
_G = np.arange(N)
_LOGFACT = gammaln(_G + 1)
_HOME, _DRAW, _AWAY = np.tril(np.ones((N, N)), -1), np.eye(N), np.triu(np.ones((N, N)), 1)
_TOTAL = np.add.outer(_G, _G)
_OVER = (_TOTAL > 2.5).astype(float)


def grid(lh, la, rho) -> np.ndarray:
    """Scoreline chances, shape (matches, home goals, away goals), with the Dixon-Coles low-score correction."""
    lh, la, rho = (np.atleast_1d(np.asarray(x, float)) for x in (lh, la, rho))
    ph = np.exp(_G * np.log(lh)[:, None] - lh[:, None] - _LOGFACT)
    pa = np.exp(_G * np.log(la)[:, None] - la[:, None] - _LOGFACT)
    m = ph[:, :, None] * pa[:, None, :]
    m[:, 0, 0] *= 1 - lh * la * rho
    m[:, 0, 1] *= 1 + lh * rho
    m[:, 1, 0] *= 1 + la * rho
    m[:, 1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum((1, 2), keepdims=True)


def _sum(m, mask):
    return (m * mask).sum((1, 2))


# Every possible (half-time home, half-time away, full-time home, full-time away): nobody loses goals after the break.
PATHS = np.array([(h, a, hg, ag) for hg in _G for ag in _G for h in range(hg + 1) for a in range(ag + 1)])
_HALF_CELL, _FULL_CELL = PATHS[:, 0] * N + PATHS[:, 1], PATHS[:, 2] * N + PATHS[:, 3]
_AFTER_CELL = (PATHS[:, 2] - PATHS[:, 0]) * N + PATHS[:, 3] - PATHS[:, 1]
_BY_HALF, _BY_FULL = np.eye(N * N)[_HALF_CELL], np.eye(N * N)[_FULL_CELL]


def join_halves(half: np.ndarray, after: np.ndarray, full: np.ndarray, iters: int = 12) -> np.ndarray:
    """Chance of each row of PATHS, shape (matches, paths).

    Starts from first half times second half, then scales in turn to the known half-time and full-time tables."""
    half, after, full = (x.reshape(len(x), -1) for x in (half, after, full))
    j = half[:, _HALF_CELL] * after[:, _AFTER_CELL]
    for _ in range(iters):
        for by, cell, want in ((_BY_HALF, _HALF_CELL, half), (_BY_FULL, _FULL_CELL, full)):
            j *= (want / np.clip(j @ by, 1e-300, None))[:, cell]
    return j


def fit_grid(p: np.ndarray, over25: np.ndarray, iters: int = 25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expected goals and scoreline table that reproduce home/draw/away chances p (n, 3) and P(over 2.5).

    Damped Gauss-Newton on (log home goals, log away goals, rho), then the table's cells are scaled so the four
    known chances match exactly.
    """
    p, over25 = np.asarray(p, float), np.clip(np.asarray(over25, float), 0.02, 0.98)
    target = np.column_stack([p[:, 0], p[:, 2], over25])

    def moments(t):
        m = grid(np.exp(t[:, 0]), np.exp(t[:, 1]), t[:, 2])
        return np.column_stack([_sum(m, _HOME), _sum(m, _AWAY), _sum(m, _OVER)])

    share = np.clip(0.5 + (p[:, 0] - p[:, 2]) * 0.35, 0.15, 0.85)
    total = 1.2 + 3 * over25
    t = np.column_stack([np.log(total * share), np.log(total * (1 - share)), np.full(len(p), -0.05)])
    for _ in range(iters):
        base = moments(t)
        err = target - base
        jac = np.empty((len(p), 3, 3))
        for j in range(3):
            step = t.copy()
            step[:, j] += 1e-5
            jac[:, :, j] = (moments(step) - base) / 1e-5
        jt = jac.transpose(0, 2, 1)
        move = np.linalg.solve(jt @ jac + 1e-7 * np.eye(3), (jt @ err[:, :, None]))[:, :, 0]
        t += np.clip(move, -0.4, 0.4)
        t[:, :2] = np.clip(t[:, :2], np.log(0.1), np.log(6))
        t[:, 2] = np.clip(t[:, 2], -0.25, 0.15)
        if np.abs(move).max() < 1e-7:
            break
    lh, la = np.exp(t[:, 0]), np.exp(t[:, 1])
    m = grid(lh, la, t[:, 2])
    for _ in range(30):
        for mask, want in ((_HOME, p[:, 0]), (_DRAW, p[:, 1]), (_AWAY, p[:, 2]), (_OVER, over25), (1 - _OVER, 1 - over25)):
            m = m * (1 + mask * (want / np.clip(_sum(m, mask), 1e-9, None) - 1)[:, None, None])
    return lh, la, m / m.sum((1, 2), keepdims=True)


@dataclass
class HalfTime:
    """Share of each side's goals that come before the break, and the low-score correction at half time."""
    home: float
    away: float
    rho: float

    @classmethod
    def fit(cls, lh, la, hthg, htag) -> "HalfTime":
        lh, la, h, a = (np.asarray(x, float) for x in (lh, la, hthg, htag))
        ok = np.isfinite(h) & np.isfinite(a)
        lh, la, h, a = lh[ok], la[ok], h[ok], a[ok]
        sh, sa = h.sum() / lh.sum(), a.sum() / la.sum()  # maximum likelihood for a Poisson scale

        def loss(r):
            t = tau(h, a, lh * sh, la * sa, r)
            return 1e12 if np.any(t <= 0) else -np.log(t).sum()

        return cls(sh, sa, float(minimize_scalar(loss, bounds=(-0.2, 0.2), method="bounded").x))

    def grid(self, lh, la) -> np.ndarray:
        return grid(np.asarray(lh) * self.home, np.asarray(la) * self.away, np.full(len(np.atleast_1d(lh)), self.rho))

    def after(self, lh, la) -> np.ndarray:
        """Goals scored after the break."""
        return grid(np.asarray(lh) * (1 - self.home), np.asarray(la) * (1 - self.away), np.zeros(len(np.atleast_1d(lh))))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


_BTTS = np.zeros((N, N))
_BTTS[1:, 1:] = 1


class SideMarkets:
    """Learns from past out-of-sample rows (backtest.build_oos), then prices every side market for new matches."""

    # Over 2.5 when nobody gives us an over/under price: our two ratings plus the market's draw chance
    # (a likely draw means few goals).
    FALLBACK = ("gs_over25", "sh_over25", "mkt_D")

    def fit(self, oos: pd.DataFrame) -> "SideMarkets":
        t = oos.dropna(subset=["mkt_H", "mkt_D", "mkt_A", "mkt_O", "hthg", "htag"])
        over = (t.hg + t.ag > 2.5).astype(int)
        self.over = LogisticRegression(alpha=1.0).fit(self._fallback_x(t), over)
        lh, la, m = fit_grid(t[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(), t.mkt_O)
        self.half = HalfTime.fit(lh, la, t.hthg, t.htag)
        # Both teams score a little more often than independent-ish goals imply; learn that shift.
        p = _logit(_sum(m, _BTTS))
        self.btts = LogisticRegression(alpha=1.0).fit(p[:, None], ((t.hg > 0) & (t.ag > 0)).astype(int))
        self.corners = CornerModel().fit(oos)
        return self

    def _fallback_x(self, df):
        return np.column_stack([_logit(df[c]) for c in self.FALLBACK])

    def predict(self, df: pd.DataFrame, p: np.ndarray) -> dict[str, np.ndarray]:
        """p: the home/draw/away chances shown for each row of df. Returns the full- and half-time tables and more."""
        x = df.reindex(columns=[*self.FALLBACK, "mkt_O"]).astype(float).reset_index(drop=True)
        x["mkt_D"] = x["mkt_D"].fillna(pd.Series(p[:, 1]))
        sharp_over = x["mkt_O"].to_numpy()
        over = np.where(np.isfinite(sharp_over), sharp_over, self.over.predict_proba(self._fallback_x(x))[:, 1])
        lh, la, m = fit_grid(p, over)
        both = self.btts.predict_proba(_logit(_sum(m, _BTTS))[:, None])[:, 1]
        for _ in range(60):
            for mask, want in ((_BTTS, both), (1 - _BTTS, 1 - both), (_OVER, over), (1 - _OVER, 1 - over),
                               (_HOME, p[:, 0]), (_DRAW, p[:, 1]), (_AWAY, p[:, 2])):
                m = m * (1 + mask * (want / np.clip(_sum(m, mask), 1e-9, None) - 1)[:, None, None])
        half = self.half.grid(lh, la)
        return {"full": m, "half": half, "paths": join_halves(half, self.half.after(lh, la), m), "xg": np.column_stack([lh, la]), "sharp_over": sharp_over,
                "corners": self.corners.predict(df, p, over)}

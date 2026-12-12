"""Remove the bookmaker margin from odds (Shin's method)."""
import numpy as np
from scipy.optimize import brentq


def shin(odds: np.ndarray) -> np.ndarray:
    """Fair probabilities from decimal odds rows (n, k) with Shin's insider-trading model.

    Shin corrects favourite-longshot bias better than proportional normalisation.
    Rows with missing odds return NaN.
    """
    odds = np.atleast_2d(np.asarray(odds, dtype=float))
    out = np.full(odds.shape, np.nan)
    for i, row in enumerate(odds):
        if not np.all(np.isfinite(row)) or np.any(row <= 1):
            continue
        pi = 1.0 / row
        book = pi.sum()
        if book <= 1:
            out[i] = pi / book
            continue

        def probs(z):
            return (np.sqrt(z * z + 4 * (1 - z) * pi * pi / book) - z) / (2 * (1 - z))

        z = brentq(lambda z: probs(z).sum() - 1, 0.0, 0.4)
        p = probs(z)
        out[i] = p / p.sum()
    return out

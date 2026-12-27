"""Every bet type the app can price, how each one is settled, and how often its predictions came true.

A bet is a short code (H, 1X, O2.5, HTX ...). Prices come from markets.SideMarkets. "Sharp" is the fair price from
the sharpest bookmaker's own odds. Only some bets have one: both teams to score and half-time bets don't, so for
those the app shows its own number and never calls a price value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import markets as mk

GROUPS = {
    "Result": {"H": "Home win", "D": "Draw", "A": "Away win"},
    "Double chance": {"1X": "Home win or draw", "12": "Home or away win", "X2": "Draw or away win"},
    "Draw no bet": {"DNB1": "Home, draw refunds", "DNB2": "Away, draw refunds"},
    "Both teams score": {"GG": "Both teams score", "NG": "Not both score"},
    "Goals": {"O1.5": "2 or more goals", "U1.5": "0 or 1 goal", "O2.5": "3 or more goals", "U2.5": "0 to 2 goals",
              "O3.5": "4 or more goals", "U3.5": "0 to 3 goals"},
    "Half time": {"HT1": "Home ahead at half time", "HTX": "Level at half time", "HT2": "Away ahead at half time",
                  "HTO0.5": "A goal before half time", "HTU0.5": "No goal before half time",
                  "HTO1.5": "2 or more before half time", "HTU1.5": "0 or 1 before half time"},
}
NAMES = {code: name for g in GROUPS.values() for code, name in g.items()}


def _from_result(p: np.ndarray) -> dict[str, np.ndarray]:
    h, d, a = p[:, 0], p[:, 1], p[:, 2]
    # Draw no bet: the stake comes back on a draw, so the fair price only weighs the two wins.
    return {"H": h, "D": d, "A": a, "1X": h + d, "12": h + a, "X2": d + a, "DNB1": h / (h + a), "DNB2": a / (h + a)}


def chances(p: np.ndarray, sharp: np.ndarray, out: dict) -> tuple[dict, dict]:
    """(ours, sharp): code -> chance per match. p, sharp: home/draw/away chances; out: SideMarkets.predict(...)."""
    full, half = out["full"], out["half"]
    ours = _from_result(p)
    ours["GG"] = mk._sum(full, mk._BTTS)
    for line in (1.5, 2.5, 3.5):
        ours[f"O{line}"] = mk._sum(full, mk._TOTAL > line)
    for code, mask in (("HT1", mk._HOME), ("HTX", mk._DRAW), ("HT2", mk._AWAY)):
        ours[code] = mk._sum(half, mask)
    for line in (0.5, 1.5):
        ours[f"HTO{line}"] = mk._sum(half, mk._TOTAL > line)
    for yes, no in (("GG", "NG"), *((f"O{x}", f"U{x}") for x in (1.5, 2.5, 3.5)), *((f"HTO{x}", f"HTU{x}") for x in (0.5, 1.5))):
        ours[no] = 1 - ours[yes]
    known = _from_result(sharp)
    known["O2.5"] = out["sharp_over"]
    known["U2.5"] = 1 - known["O2.5"]
    return ours, known


def _top(m: np.ndarray, n: int = 3) -> list:
    best = np.argsort(m, axis=None)[::-1][:n]
    return [[f"{i // mk.N}-{i % mk.N}", round(float(m.flat[i]), 4)] for i in best]


def cards(p: np.ndarray, sharp: np.ndarray, out: dict) -> list[dict]:
    """One plain dict per match, ready for JSON: chances per bet, most likely scores, expected goals."""
    ours, known = chances(p, sharp, out)

    def r(x):
        return round(float(x), 4) if np.isfinite(x) else None

    return [{"sel": {c: [r(ours[c][i]), r(known[c][i]) if c in known else None] for c in NAMES},
             "scores": _top(out["full"][i]), "half": _top(out["half"][i]), "xg": [r(x) for x in out["xg"][i]]}
            for i in range(len(p))]


def outcome(code: str, hg, ag, hthg=np.nan, htag=np.nan) -> bool | None:
    """True = won, False = lost, None = stake refunded. Raises ValueError if the half-time score is missing."""
    if code.startswith("HT"):
        if pd.isna(hthg) or pd.isna(htag):
            raise ValueError("no half-time score")
        code, hg, ag = code[2:], hthg, htag
        code = {"1": "H", "X": "D", "2": "A"}.get(code, code)
    if code.startswith("DNB"):
        return None if hg == ag else (hg > ag) == (code == "DNB1")
    if code[0] in "OU" and code[1:]:
        return bool((hg + ag > float(code[1:])) == (code[0] == "O"))
    return bool({"H": hg > ag, "D": hg == ag, "A": hg < ag, "1X": hg >= ag, "12": hg != ag, "X2": hg <= ag,
                 "GG": hg > 0 and ag > 0, "NG": hg == 0 or ag == 0}[code])


# ---------------------------------------------------------------- track record

ANSWERS = [  # (what is asked, codes to choose between)
    ("Full-time result", ["H", "D", "A"]), ("Double chance", ["1X", "12", "X2"]), ("Draw no bet", ["DNB1", "DNB2"]),
    ("Both teams score", ["GG", "NG"]), ("Goals: over or under 1.5", ["O1.5", "U1.5"]),
    ("Goals: over or under 2.5", ["O2.5", "U2.5"]), ("Goals: over or under 3.5", ["O3.5", "U3.5"]),
    ("Half-time result", ["HT1", "HTX", "HT2"]), ("A goal before half time", ["HTO0.5", "HTU0.5"]),
    ("Half time: over or under 1.5", ["HTO1.5", "HTU1.5"])]


def _loss(prob):
    return float(-np.log(np.clip(prob, 1e-9, 1)).mean())


def accuracy(oos: pd.DataFrame) -> pd.DataFrame:
    """For each bet type: how often the likeliest answer was right, against always giving the most common answer.

    Every season is predicted by a version trained only on earlier seasons. Draws are left out of draw no bet.
    log_loss judges the chances themselves (lower is better); base_loss is the same for past averages.
    """
    from .backtest import add_blends
    ev = add_blends(oos, kinds=("market_blend",)).dropna(subset=["hthg", "htag"])
    ours, won, usual = [], [], []
    score_hits, half_hits, score_said, half_said, score_usual, half_usual = ([] for _ in range(6))
    past_wins = _wins(oos.dropna(subset=["hthg", "htag"]))
    for s in sorted(ev.season.unique()):
        past, now = oos[oos.season < s], ev[ev.season == s]
        p = now[[f"market_blend_{k}" for k in "HDA"]].to_numpy()
        out = mk.SideMarkets().fit(past).predict(now, p)
        ours.append(pd.DataFrame(chances(p, p, out)[0], index=now.index)[list(NAMES)])
        won.append(_wins(now))
        base = past_wins[past_wins.index.isin(past.index)].mean()
        usual.append(pd.DataFrame([base] * len(now), index=now.index))
        for m, h, a, said, hits, usual_hits, ph, pa in (
                (out["full"], now.hg, now.ag, score_said, score_hits, score_usual, past.hg, past.ag),
                (out["half"], now.hthg, now.htag, half_said, half_hits, half_usual, past.hthg, past.htag)):
            flat, real = m.reshape(len(m), -1), (h * mk.N + a).to_numpy()
            said.append(flat.max(1))
            hits.append(flat.argmax(1) == real)
            usual_hits.append(real == (ph * mk.N + pa).mode()[0])
    ours, won, usual = pd.concat(ours), pd.concat(won), pd.concat(usual)
    rows = []
    for name, codes in ANSWERS:
        w = won[codes].dropna().astype(float)
        q, b, y = ours.loc[w.index, codes].to_numpy(), usual.loc[w.index, codes].to_numpy(), w.to_numpy()
        i = np.arange(len(w))
        k = q.shape[1] > 2 and name == "Double chance"  # two of three win each time, so score each as yes/no
        loss = (lambda z: _loss(np.where(y > 0, z, 1 - z)) if k else _loss((z * y).sum(1)))
        rows.append({"bet": name, "matches": len(w), "right": y[i, q.argmax(1)].mean(), "said": q.max(1).mean(),
                     "usual": y[i, b.argmax(1)].mean(), "log_loss": loss(q), "base_loss": loss(b)})
    for name, hits, said, us in (("Exact full-time score", score_hits, score_said, score_usual),
                                 ("Exact half-time score", half_hits, half_said, half_usual)):
        rows.append({"bet": name, "matches": len(won), "right": np.concatenate(hits).mean(),
                     "said": np.concatenate(said).mean(), "usual": np.concatenate(us).mean()})
    return pd.DataFrame(rows)


def _wins(df: pd.DataFrame) -> pd.DataFrame:
    """1 / 0 / NaN (refund) per match and code."""
    return pd.DataFrame([{c: np.nan if (o := outcome(c, r.hg, r.ag, r.hthg, r.htag)) is None else float(o) for c in NAMES}
                         for r in df.itertuples()], index=df.index)


def report(oos: pd.DataFrame) -> str:
    a = accuracy(oos)
    t = pd.DataFrame({"prediction": a.bet, "matches": a.matches,
                      "right": (100 * a.right).map("{:.1f}%".format), "app said": (100 * a.said).map("{:.1f}%".format),
                      "always the usual answer": (100 * a.usual).map("{:.1f}%".format),
                      "log loss": a.log_loss.map(lambda x: "" if pd.isna(x) else f"{x:.4f}"),
                      "log loss, past averages": a.base_loss.map(lambda x: "" if pd.isna(x) else f"{x:.4f}")})
    return ("# Goals, half-time and side bets: accuracy\n\n"
            "Every season predicted by a version trained only on earlier seasons (`python -m footy markets`).\n\n"
            "- **right**: how often the likeliest answer happened. **app said**: the chance it gave that answer. "
            "The two should match.\n- **always the usual answer**: score from giving the most common past answer every time.\n"
            "- Log loss judges the chances themselves; lower is better.\n\n" + t.to_markdown(index=False) + "\n\n"
            "Being right often is not the same as profit: likely bets pay little. None of these has been shown to beat "
            "a bookmaker. We have no past prices for both teams to score or half-time bets, so those can't be tested "
            "for profit, and the app never marks them as value.\n")

"""Every bet type the app can price, how each one is settled, and how often its predictions came true.

A bet is a short code (H, 1X, O2.5, HTX ...). Prices come from markets.SideMarkets. "Sharp" is the fair price from
the sharpest bookmaker's own odds. Only some bets have one: both teams to score, half-time, first-goal and corner bets
don't, so for those the app shows its own number and never calls a price value.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import corners as cr, markets as mk

LINES, HALF_LINES, TEAM_LINES = (0.5, 1.5, 2.5, 3.5, 4.5), (0.5, 1.5, 2.5), (0.5, 1.5, 2.5)
SCORES = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (0, 0), (1, 1), (2, 2), (3, 3),
          (0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
_AT_HT = {"1": "Home ahead", "X": "Level", "2": "Away ahead"}
_AT_FT = {"1": "home win", "X": "draw", "2": "away win"}


def _lines(prefix, lines, end=""):
    return {f"{prefix}{s}{x}": f"{w} {x}{end}" for x in lines for s, w in (("O", "Over"), ("U", "Under"))}


def _either(team, code):
    return {f"WE{code}Y": f"{team} wins at least one half", f"WE{code}N": f"{team} wins neither half"}


# The first 13 follow the order and names of the bookmaker app elias uses; the rest are other common bets.
GROUPS = {
    "Result (3 way)": {"H": "Home win", "D": "Draw", "A": "Away win"},
    "Both teams to score": {"GG": "Both teams score", "NG": "Not both score"},
    "Double chance": {"1X": "Home win or draw", "12": "Home or away win", "X2": "Draw or away win"},
    "Total goals over / under": _lines("", LINES),
    "Half-time result": {"HT1": "Home ahead at half time", "HTX": "Level at half time", "HT2": "Away ahead at half time"},
    "Half-time total goals over / under": _lines("HT", HALF_LINES),
    "Half-time / full time": {f"HF{h}{f}": f"{_AT_HT[h]}, then {_AT_FT[f]}" for h in "1X2" for f in "1X2"},
    "Odd or even total": {"ODD": "Odd number of goals", "EVEN": "Even number of goals (0 counts)"},
    "Draw no bet": {"DNB1": "Home, draw refunds", "DNB2": "Away, draw refunds"},
    "Half-time both teams to score": {"HTGG": "Both score before half time", "HTNG": "Not both before half time"},
    "Result and total goals (2.5)": {f"{r}_{s}2.5": f"{n} and {w} 2.5" for r, n in (("H", "Home win"), ("D", "Draw"), ("A", "Away win"))
                                     for s, w in (("O", "over"), ("U", "under"))},
    "Result and both teams to score": {f"{r}_{s}": f"{n}, {w}" for r, n in (("H", "Home win"), ("D", "Draw"), ("A", "Away win"))
                                       for s, w in (("GG", "both score"), ("NG", "not both score"))},
    "Win either half": {**_either("Home", 1), **_either("Away", 2)},
    "Team goals over / under": {**{c: f"Home {n.lower()}" for c, n in _lines("T1", TEAM_LINES).items()},
                                **{c: f"Away {n.lower()}" for c, n in _lines("T2", TEAM_LINES).items()}},
    "Win without conceding": {"WN1Y": "Home wins, away scores 0", "WN1N": "Any other home result",
                              "WN2Y": "Away wins, home scores 0", "WN2N": "Any other away result"},
    "Winning margin": {"MG1B1": "Home by 1", "MG1B2": "Home by 2 or more", "MGX": "Draw", "MG2B1": "Away by 1", "MG2B2": "Away by 2 or more"},
    "Half with most goals": {"MH1": "First half", "MHX": "Same in both", "MH2": "Second half"},
    "First team to score": {"FG1": "Home scores first", "FGX": "No goals", "FG2": "Away scores first"},
    "Total corners over / under": {f"CR{s}{x}": f"{w} {x} corners" for x in cr.LINES for s, w in (("O", "Over"), ("U", "Under"))},
    "Most corners": {"CR1": "Home takes more corners", "CRX": "Same number", "CR2": "Away takes more corners"},
    "Correct score": {**{f"CS{h}-{a}": f"{h}-{a}" for h, a in SCORES}, "CSO": "Any other score"},
}
NAMES = {code: name for g in GROUPS.values() for code, name in g.items()}
GOAL_BETS = [c for c in NAMES if c[:2] != "CR"]  # priced from the scorelines; corners have their own model


def _from_result(p: np.ndarray) -> dict[str, np.ndarray]:
    h, d, a = p[:, 0], p[:, 1], p[:, 2]
    # Draw no bet: the stake comes back on a draw, so the fair price only weighs the two wins.
    return {"H": h, "D": d, "A": a, "1X": h + d, "12": h + a, "X2": d + a, "DNB1": h / (h + a), "DNB2": a / (h + a)}


@lru_cache(maxsize=1)
def _payoffs() -> tuple[np.ndarray, np.ndarray]:
    """How often a bet wins and how often it is refunded, for each row of markets.PATHS and each code in GOAL_BETS.

    Built with outcome(), so a bet is always priced by the same rule that settles it. Who scored first is the one
    thing a path can leave open, so those bets get a share."""
    def one(c, h, a, hg, ag):
        return first_goal(hg, ag, h, a)["1X2".index(c[2])] if c[:2] == "FG" else outcome(c, hg, ag, h, a)

    res = [[one(c, *path) for c in GOAL_BETS] for path in mk.PATHS.tolist()]
    return np.array([[r or 0 for r in x] for x in res], float), np.array([[r is None for r in x] for x in res], float)


def first_goal(hg, ag, hthg=np.nan, htag=np.nan) -> tuple[float, float, float]:
    """Chance that home scored first, nobody scored, away scored first, given the half-time and full-time scores.

    Usually certain: 1-0 at the break means home did. If both teams scored in the half with the first goal, the order
    isn't in the scores; every order is taken as equally likely, so 2-1 gives home two chances in three."""
    if hg + ag == 0:
        return 0.0, 1.0, 0.0
    if hg > 0 and ag > 0 and (pd.isna(hthg) or pd.isna(htag)):
        raise ValueError("no half-time score")
    h, a = (hthg, htag) if hg > 0 and ag > 0 and hthg + htag > 0 else (hg, ag)
    return h / (h + a), 0.0, a / (h + a)


def chances(p: np.ndarray, sharp: np.ndarray, out: dict) -> tuple[dict, dict]:
    """(ours, sharp): code -> chance per match. p, sharp: home/draw/away chances; out: SideMarkets.predict(...)."""
    pays, refunds = _payoffs()
    # Adding up the paths on which a bet wins; when the stake can come back, only the other paths count.
    q = np.clip(out["paths"] @ pays / (1 - out["paths"] @ refunds), 1e-4, 1)
    ours = {**dict(zip(GOAL_BETS, q.T)), **_from_result(p), **out["corners"]}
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

    return [{"sel": {c: [r(ours[c][i]), r(known[c][i]) if c in known else None] for c in NAMES if c in ours},
             "scores": _top(out["full"][i]), "half": _top(out["half"][i]), "xg": [r(x) for x in out["xg"][i]]}
            for i in range(len(p))]


def outcome(code: str, hg, ag, hthg=np.nan, htag=np.nan, hc=np.nan, ac=np.nan, first: str | None = None) -> bool | None:
    """True = won, False = lost, None = stake refunded. Raises ValueError if the result doesn't settle it yet.

    first: "1" or "2", the team that scored first, for when the scores alone don't show it."""
    if code[:2] == "CR":
        if pd.isna(hc) or pd.isna(ac):
            raise ValueError("no corner counts")
        return outcome({"1": "H", "X": "D", "2": "A"}.get(code[2:], code[2:]), hc, ac)
    if code[:2] == "FG":
        if hg > 0 and ag > 0 and first:
            return code[2] == first
        share = first_goal(hg, ag, hthg, htag)["1X2".index(code[2])]
        if 0 < share < 1:
            raise ValueError("the scores don't show who scored first")
        return share == 1
    if code[:2] in ("HT", "HF", "WE", "MH") and (pd.isna(hthg) or pd.isna(htag)):
        raise ValueError("no half-time score")
    if "_" in code:  # two bets that must both win, e.g. H_O2.5
        return all(outcome(c, hg, ag) for c in code.split("_"))
    kind, rest = code[:2], code[2:]
    if kind == "HT":
        return outcome({"1": "H", "X": "D", "2": "A"}.get(rest, rest), hthg, htag)
    if kind == "HF":
        return outcome("HT" + rest[0], hg, ag, hthg, htag) and outcome({"1": "H", "X": "D", "2": "A"}[rest[1]], hg, ag)
    if kind == "WE":
        won = hthg > htag or hg - hthg > ag - htag if rest[0] == "1" else hthg < htag or hg - hthg < ag - htag
        return bool(won) == (rest[1] == "Y")
    if kind == "MH":
        first, second = hthg + htag, hg + ag - hthg - htag
        return bool({"1": first > second, "X": first == second, "2": first < second}[rest])
    if kind in ("T1", "T2"):
        return outcome(rest, hg if kind == "T1" else ag, 0)
    if kind == "WN":
        return bool(hg > 0 and ag == 0 if rest[0] == "1" else ag > 0 and hg == 0) == (rest[1] == "Y")
    if kind == "MG":
        gap = hg - ag if rest[0] == "1" else ag - hg
        return bool(gap == 0 if rest == "X" else gap == 1 if rest[2] == "1" else gap >= 2)
    if kind == "CS":
        return (hg, ag) not in SCORES if rest == "O" else rest == f"{hg:.0f}-{ag:.0f}"
    if code in ("ODD", "EVEN"):
        return bool((hg + ag) % 2 == (code == "ODD"))
    if code.startswith("DNB"):
        return None if hg == ag else bool((hg > ag) == (code == "DNB1"))
    if code[0] in "OU":
        return bool((hg + ag > float(code[1:])) == (code[0] == "O"))
    return bool({"H": hg > ag, "D": hg == ag, "A": hg < ag, "1X": hg >= ag, "12": hg != ag, "X2": hg <= ag,
                 "GG": hg > 0 and ag > 0, "NG": hg == 0 or ag == 0}[code])


# ---------------------------------------------------------------- track record

ANSWERS = [  # (what is asked, codes to choose between)
    ("Full-time result", ["H", "D", "A"]), ("Double chance", ["1X", "12", "X2"]), ("Draw no bet", ["DNB1", "DNB2"]),
    ("Both teams score", ["GG", "NG"]), ("Goals: over or under 1.5", ["O1.5", "U1.5"]),
    ("Goals: over or under 2.5", ["O2.5", "U2.5"]), ("Goals: over or under 3.5", ["O3.5", "U3.5"]),
    ("Half-time result", ["HT1", "HTX", "HT2"]), ("A goal before half time", ["HTO0.5", "HTU0.5"]),
    ("Half time: over or under 1.5", ["HTO1.5", "HTU1.5"]),
    *((name, list(GROUPS[name])) for name in (
        "Half-time / full time", "Odd or even total", "Half-time both teams to score", "Result and total goals (2.5)",
        "Result and both teams to score")),
    ("Home wins a half", ["WE1Y", "WE1N"]), ("Away wins a half", ["WE2Y", "WE2N"]),
    ("Home goals: over or under 1.5", ["T1O1.5", "T1U1.5"]), ("Away goals: over or under 1.5", ["T2O1.5", "T2U1.5"]),
    ("Home wins without conceding", ["WN1Y", "WN1N"]), ("Away wins without conceding", ["WN2Y", "WN2N"]),
    ("Winning margin", list(GROUPS["Winning margin"])), ("First team to score*", list(GROUPS["First team to score"])),
    *((f"Corners: over or under {x}", [f"CRO{x}", f"CRU{x}"]) for x in (8.5, 9.5, 10.5)),
    ("Most corners", list(GROUPS["Most corners"])), ("Half with most goals", list(GROUPS["Half with most goals"]))]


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
        ours.append(pd.DataFrame(chances(p, p, out)[0], index=now.index).reindex(columns=list(NAMES)))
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
        loss = (lambda z: _loss(np.where(y > 0, z, 1 - z)) if k else float(-(y * np.log(np.clip(z, 1e-9, 1))).sum(1).mean()))
        rows.append({"bet": name, "matches": len(w), "right": y[i, q.argmax(1)].mean(), "said": q.max(1).mean(),
                     "usual": y[i, b.argmax(1)].mean(), "log_loss": loss(q), "base_loss": loss(b)})
    for name, hits, said, us in (("Exact full-time score", score_hits, score_said, score_usual),
                                 ("Exact half-time score", half_hits, half_said, half_usual)):
        rows.append({"bet": name, "matches": len(won), "right": np.concatenate(hits).mean(),
                     "said": np.concatenate(said).mean(), "usual": np.concatenate(us).mean()})
    return pd.DataFrame(rows)


def _wins(df: pd.DataFrame) -> pd.DataFrame:
    """1 / 0 / NaN (refund, or no corner counts) per match and code. Who scored first can be a share, see first_goal."""
    def one(c, *k):
        o = first_goal(*k)["1X2".index(c[2])] if c[:2] == "FG" else outcome(c, *k)
        return np.nan if o is None else float(o)

    def corner(c, hc, ac):
        return np.nan if pd.isna(hc) or pd.isna(ac) else float(outcome(c, 0, 0, hc=hc, ac=ac))

    parts = []
    for codes, cols, fn in ((GOAL_BETS, ["hg", "ag", "hthg", "htag"], one),
                            ([c for c in NAMES if c[:2] == "CR"], ["hc", "ac"], corner)):
        keys = list(df.reindex(columns=cols).itertuples(index=False, name=None))
        known = {k: [fn(c, *k) for c in codes] for k in set(keys)}
        parts.append(pd.DataFrame([known[k] for k in keys], index=df.index, columns=codes))
    return pd.concat(parts, axis=1)


def first_goal_check(oos: pd.DataFrame) -> pd.DataFrame:
    """What the scores prove about the first goal, against what the app expected them to prove."""
    from .backtest import add_blends
    ev = add_blends(oos, kinds=("market_blend",)).dropna(subset=["hthg", "htag"])
    paths = np.array([first_goal(hg, ag, h, a) for h, a, hg, ag in mk.PATHS.tolist()])
    real = np.array([first_goal(*k) for k in zip(ev.hg, ev.ag, ev.hthg, ev.htag)])
    said = np.zeros(4)
    sort = lambda f: np.column_stack([f == 1, ((f > 0) & (f < 1)).any(1)]).astype(float)
    for s in sorted(ev.season.unique()):
        now = ev[ev.season == s]
        out = mk.SideMarkets().fit(oos[oos.season < s]).predict(now, now[[f"market_blend_{k}" for k in "HDA"]].to_numpy())
        said += (out["paths"] @ sort(paths)).sum(0)
    return pd.DataFrame({"what the scores show": ["home scored first", "no goals", "away scored first", "not clear"],
                         "app said": said / len(ev), "happened": sort(real).mean(0)})


def report(oos: pd.DataFrame) -> str:
    a = accuracy(oos)
    f = first_goal_check(oos)
    for c in ("app said", "happened"):
        f[c] = (100 * f[c]).map("{:.1f}%".format)
    t = pd.DataFrame({"prediction": a.bet, "matches": a.matches,
                      "right": (100 * a.right).map("{:.1f}%".format), "app said": (100 * a.said).map("{:.1f}%".format),
                      "always the usual answer": (100 * a.usual).map("{:.1f}%".format),
                      "log loss": a.log_loss.map(lambda x: "" if pd.isna(x) else f"{x:.4f}"),
                      "log loss, past averages": a.base_loss.map(lambda x: "" if pd.isna(x) else f"{x:.4f}")})
    return ("# Goals, half-time, corners and side bets: accuracy\n\n"
            "Every season predicted by a version trained only on earlier seasons (`python -m footy markets`).\n\n"
            "- **right**: how often the likeliest answer happened. **app said**: the chance it gave that answer. "
            "The two should match.\n- **always the usual answer**: score from giving the most common past answer every time.\n"
            "- Log loss judges the chances themselves; lower is better.\n\n" + t.to_markdown(index=False) + "\n\n"
            "## First team to score: what could be checked\n\n"
            "\\* Our data has half-time and full-time scores but not goal times. In most matches they still prove who scored "
            "first (1-0 at the break, say). Where both teams scored in the same half they don't, so those matches count as a "
            "share: 2-1 gives home two thirds. The 'right' figure for this bet rests on that assumption. The table below "
            "doesn't: it compares what the scores prove with what the app expected.\n\n" + f.to_markdown(index=False) + "\n\n"
            "Being right often is not the same as profit: likely bets pay little. None of these has been shown to beat "
            "a bookmaker. We have no past prices for both teams to score, half-time, first-goal or corner bets, so those can't be tested "
            "for profit, and the app never marks them as value.\n")

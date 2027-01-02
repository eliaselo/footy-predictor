"""Export the numbers behind the shareable web page (webpage/index.html) to webpage/data.json.

  python -m footy download && python -m footy export-web [--log paper-log/paper_bets.csv] [--previous old.json]

--previous is the data.json now on the page. Its matches that have kicked off stay for a week, with the chances given
before kick-off, so the page can show which predictions came true.

Only predictions, public results and the practice log go in. Settings (and so the OddsPapi key) are never read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import backtest as bt, bets, markets as mk
from .data import DATA_DIR, FIXTURES_URL, LEAGUES, load_feeders, load_fixtures, load_results
from .odds import shin
from .predict import predict_fixtures

OUT = Path(__file__).resolve().parent.parent / "webpage" / "data.json"
MIN_EDGE = 0.03
KEEP_DAYS = 7

# The bet types the match list can switch between: (button, name in bets.ANSWERS, codes). Add a line to add a button.
SUREST = "Surest pick"
LIST = [
    ("Result", "Full-time result", ["H", "D", "A"]),
    (SUREST, SUREST, ["H", "D", "A", "1X", "12", "X2", "O1.5", "U1.5", "O2.5", "U2.5", "O3.5", "U3.5", "GG", "NG"]),
    ("Double chance", "Double chance", ["1X", "12", "X2"]),
    ("Goals 2.5", "Goals: over or under 2.5", ["O2.5", "U2.5"]),
    ("Goals 1.5", "Goals: over or under 1.5", ["O1.5", "U1.5"]),
    ("Both teams score", "Both teams score", ["GG", "NG"]),
    ("Half-time goals", "Half time: over or under 1.5", ["HTO1.5", "HTU1.5"]),
    ("Half-time result", "Half-time result", ["HT1", "HTX", "HT2"]),
    ("First to score", "First team to score*", ["FG1", "FGX", "FG2"]),
    ("Corners 9.5", "Corners: over or under 9.5", ["CRO9.5", "CRU9.5"]),
    ("Most corners", "Most corners", ["CR1", "CRX", "CR2"]),
    ("Draw no bet", "Draw no bet", ["DNB1", "DNB2"]),
    ("Exact score", "Exact full-time score", [f"CS{h}-{a}" for h, a in bets.SCORES]),
]
# football-data's short names, spelled out for display only. Saved bets keep the short ones.
FULL_NAMES = {
    "Man United": "Manchester United", "Man City": "Manchester City", "Nott'm Forest": "Nottingham Forest",
    "Wolves": "Wolverhampton", "Ath Madrid": "Atletico Madrid", "Ath Bilbao": "Athletic Bilbao", "Sociedad": "Real Sociedad",
    "Espanol": "Espanyol", "Vallecano": "Rayo Vallecano", "La Coruna": "Deportivo La Coruna", "Santander": "Racing Santander",
    "Betis": "Real Betis", "Celta": "Celta Vigo", "Paris SG": "Paris Saint-Germain", "Ein Frankfurt": "Eintracht Frankfurt",
    "M'gladbach": "Borussia Monchengladbach", "Dortmund": "Borussia Dortmund", "Leverkusen": "Bayer Leverkusen",
    "FC Koln": "Cologne", "Milan": "AC Milan"}


def _r(x, n):
    return round(float(x), n) if pd.notna(x) and np.isfinite(x) else None


def odds_time() -> str | None:
    """When the odds file was last published, so the page doesn't pass its own update time off as the odds' age."""
    try:
        r = requests.head(FIXTURES_URL, timeout=20, allow_redirects=True, headers={"User-Agent": "footy-model/0.1"})
        return pd.Timestamp(r.headers["Last-Modified"]).strftime("%Y-%m-%dT%H:%MZ")
    except (requests.RequestException, KeyError, ValueError):
        return None


def kickoffs() -> dict:
    """(home, away) -> kick-off in UTC. football-data lists UK times."""
    f = pd.read_csv(DATA_DIR / "fixtures.csv", encoding="utf-8-sig", encoding_errors="replace")
    if "Time" not in f:
        return {}
    t = pd.to_datetime(f.Date + " " + f.Time.astype(str), format="%d/%m/%Y %H:%M", errors="coerce")
    t = t.dt.tz_localize("Europe/London").dt.tz_convert("UTC")
    return {(h, a): x.strftime("%Y-%m-%dT%H:%MZ") for h, a, x in zip(f.HomeTeam, f.AwayTeam, t) if pd.notna(x)}


def matches(results: pd.DataFrame, oos: pd.DataFrame) -> list[dict]:
    fx = load_fixtures()
    fx = fx[fx.date >= pd.Timestamp.today().normalize()]
    if fx.empty:
        return []
    ko, rows = kickoffs(), []
    for _, r in predict_fixtures(results, fx, oos, min_edge=MIN_EDGE).sort_values(["date", "league"]).iterrows():
        src = "blend" if pd.notna(r.blend_H) else "model"
        rows.append({"date": r.date.strftime("%Y-%m-%d"), "kickoff": ko.get((r.home, r.away)),
                     "league": LEAGUES[r.league], "home": r.home, "away": r.away,
                     "p": [_r(r[f"{src}_{k}"], 4) for k in "HDA"],
                     "sharp": [_r(1 / r[f"mkt_{k}"], 3) for k in "HDA"],
                     "best": [_r(r[f"max_{k}"], 2) for k in "HDA"],
                     "xg": [_r(x, 2) for x in r.bets["xg"]], "pick": r.pick, "sel": r.bets["sel"],
                     "scores": r.bets["scores"], "half": r.bets["half"]})
    return rows


def _game(x) -> dict:
    return {"date": x.date.strftime("%Y-%m-%d"), "home": x.home, "away": x.away, "score": f"{x.hg}-{x.ag}"}


def team_stats(games: pd.DataFrame, team: str, home: bool) -> dict | None:
    """This season's league averages for one team. games: its matches this season."""
    if games.empty:
        return None
    at = (games.home == team).to_numpy()
    gf, ga = np.where(at, games.hg, games.ag), np.where(at, games.ag, games.hg)
    sot = np.where(at, games.hst, games["ast"]).astype(float)
    cor = np.where(at, games.hc, games.ac).astype(float)
    here = at == home
    return {"played": len(games), "scored": _r(gf.mean(), 2), "conceded": _r(ga.mean(), 2),
            "onTarget": _r(np.nanmean(sot), 1) if np.isfinite(sot).any() else None,
            "corners": _r(np.nanmean(cor), 1) if np.isfinite(cor).any() else None,
            "over25": _r((gf + ga > 2.5).mean(), 3), "both": _r(((gf > 0) & (ga > 0)).mean(), 3), "clean": _r((ga == 0).mean(), 3),
            "venue": [int(((gf > ga) & here).sum()), int(((gf == ga) & here).sum()), int(((gf < ga) & here).sum())]}


def background(played: pd.DataFrame, home: str, away: str, before, n: int = 5) -> dict:
    """What a fan looks up before a match: last league games, past meetings, season averages. Newest first."""
    d = played[played.date < pd.Timestamp(before)]
    of = {t: d[(d.home == t) | (d.away == t)] for t in (home, away)}
    meet = of[home][(of[home].home == away) | (of[home].away == away)]

    def last(g):
        return [_game(x) for x in g.sort_values("date").tail(n)[::-1].itertuples()]

    season = d.season.max() if len(d) else None
    return {"form": [last(of[home]), last(of[away])], "meetings": last(meet),
            "stats": [team_stats(of[t][of[t].season == season], t, t == home) for t in (home, away)]}


def kept(previous: str | None, now: list[dict], at: pd.Timestamp) -> list[dict]:
    """Matches from the last published file that have kicked off, if they were predicted before kick-off."""
    if not previous or not Path(previous).exists():
        return []
    old = json.loads(Path(previous).read_text())
    # A match that has started keeps its chances from before kick-off, even if today's fixtures still list it.
    have = {(m["date"], m["home"], m["away"]) for m in now if not m.get("kickoff") or pd.Timestamp(m["kickoff"]) > at}
    out = []
    for m in old["matches"]:
        ko = pd.Timestamp(m["kickoff"]) if m.get("kickoff") else None
        seen = pd.Timestamp(m.get("predicted") or old["updated"])
        if ko is not None and seen < ko <= at and at - ko < pd.Timedelta(days=KEEP_DAYS) and (m["date"], m["home"], m["away"]) not in have:
            out.append({**m, "predicted": seen.strftime("%Y-%m-%dT%H:%MZ")})
    return out


def recent_results(results: pd.DataFrame, days: int = 45) -> list[dict]:
    """Finished games with fair closing odds, so the page can settle practice bets by itself."""
    r = results[results.date >= results.date.max() - pd.Timedelta(days=days)]
    fair = shin(r[[f"close_{k}" for k in "HDA"]].to_numpy(float))
    return [{"date": x.date.strftime("%Y-%m-%d"), "home": x.home, "away": x.away, "score": f"{x.hg}-{x.ag}",
             "half": f"{x.hthg:.0f}-{x.htag:.0f}" if pd.notna(getattr(x, "hthg", None)) and pd.notna(x.htag) else None,
             "corners": f"{x.hc:.0f}-{x.ac:.0f}" if pd.notna(getattr(x, "hc", None)) and pd.notna(x.ac) else None,
             "result": "HDA"[int(x.result)], "close": [_r(1 / p, 3) for p in f]}
            for x, f in zip(r.itertuples(), fair)]


def calibration(oos: pd.DataFrame) -> dict:
    """Predicted chance vs what happened, each season predicted only from earlier ones."""
    pred = bt.add_blends(oos, kinds=("market_blend",))
    p = pred[[f"market_blend_{k}" for k in "HDA"]].to_numpy()
    hit = np.eye(3)[pred.result.astype(int)]
    bins = np.minimum((p * 10).astype(int), 9)
    rows = [{"said": _r(p[bins == b].mean(), 4), "happened": _r(hit[bins == b].mean(), 4), "n": int((bins == b).sum())}
            for b in range(10) if (bins == b).sum() >= 100]
    return {"matches": len(pred), "from": int(pred.date.dt.year.min()), "to": int(pred.date.dt.year.max()), "rows": rows}


def accuracy(oos: pd.DataFrame) -> list[dict]:
    return [{"bet": a.bet, "right": _r(a.right, 4), "usual": _r(a.usual, 4)} for a in bets.accuracy(oos).itertuples()]


def surest_accuracy(oos: pd.DataFrame) -> dict:
    """Same test as bets.accuracy, for taking the single likeliest answer across several bet types."""
    codes = next(c for _, a, c in LIST if a == SUREST)
    ev = bt.add_blends(oos, kinds=("market_blend",)).dropna(subset=["hthg", "htag"])
    right, usual = [], []
    for s in sorted(ev.season.unique()):
        past, now = oos[oos.season < s], ev[ev.season == s]
        p = now[[f"market_blend_{k}" for k in "HDA"]].to_numpy()
        ours = bets.chances(p, p, mk.SideMarkets().fit(past).predict(now, p))[0]
        q = np.column_stack([ours[c] for c in codes])
        won = np.array([[bets.outcome(c, h, a) for c in codes] for h, a in zip(now.hg, now.ag)], float)
        base = np.mean([[bets.outcome(c, h, a) for c in codes] for h, a in zip(past.hg, past.ag)], axis=0)
        right.append(won[np.arange(len(won)), q.argmax(1)])
        usual.append(won[:, base.argmax()])
    return {"bet": SUREST, "right": _r(np.concatenate(right).mean(), 4), "usual": _r(np.concatenate(usual).mean(), 4)}


def practice_log(path: str | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    d = pd.read_csv(path)
    return [{"date": b.date, "home": b.home, "away": b.away, "pick": b.pick, "odds": _r(b.odds, 2),
             "stake": _r(b.stake, 2), "status": b.status, "score": b.score if isinstance(b.score, str) else None,
             "pnl": _r(b.pnl, 2), "clv": _r(b.clv, 4)} for b in d.itertuples()]


def export(log: str | None = None, previous: str | None = None) -> dict:
    oos = pd.read_csv(bt.OOS_PATH, parse_dates=["date"])
    results, at = load_results(), pd.Timestamp.now("UTC")
    played = pd.concat([results, load_feeders()], ignore_index=True)
    ms = matches(results, oos)
    old = kept(previous, ms, at)
    done = {(m["date"], m["home"], m["away"]) for m in old}
    ms = old + [m for m in ms if (m["date"], m["home"], m["away"]) not in done]
    for m in ms:
        m.update(background(played, m["home"], m["away"], m["date"]))
    acc = [*accuracy(oos), surest_accuracy(oos)]
    by = {a["bet"]: a for a in acc}
    out = {"updated": at.strftime("%Y-%m-%dT%H:%MZ"), "oddsFrom": odds_time(), "minEdge": MIN_EDGE, "matches": ms, "results": recent_results(results),
           "groups": {g: list(c.items()) for g, c in bets.GROUPS.items()},
           "list": [{"name": n, "codes": c, "right": by[a]["right"], "usual": by[a]["usual"]} for n, a, c in LIST],
           "names": FULL_NAMES, "calibration": calibration(oos), "accuracy": acc, "log": practice_log(log)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=0, allow_nan=False))
    print(f"Saved {OUT}: {len(ms)} matches, {len(out['results'])} results, {len(out['log'])} logged bets")
    return out

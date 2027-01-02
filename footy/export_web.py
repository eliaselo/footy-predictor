"""Export the numbers behind the shareable web page (webpage/index.html) to webpage/data.json.

  python -m footy download && python -m footy export-web [--log paper-log/paper_bets.csv]

Only predictions, public results and the practice log go in. Settings (and so the OddsPapi key) are never read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt, bets
from .data import DATA_DIR, LEAGUES, load_fixtures, load_results
from .odds import shin
from .predict import predict_fixtures

OUT = Path(__file__).resolve().parent.parent / "webpage" / "data.json"
MIN_EDGE = 0.03


def _r(x, n):
    return round(float(x), n) if pd.notna(x) and np.isfinite(x) else None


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


def practice_log(path: str | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    d = pd.read_csv(path)
    return [{"date": b.date, "home": b.home, "away": b.away, "pick": b.pick, "odds": _r(b.odds, 2),
             "stake": _r(b.stake, 2), "status": b.status, "score": b.score if isinstance(b.score, str) else None,
             "pnl": _r(b.pnl, 2), "clv": _r(b.clv, 4)} for b in d.itertuples()]


def export(log: str | None = None) -> dict:
    oos = pd.read_csv(bt.OOS_PATH, parse_dates=["date"])
    results = load_results()
    out = {"updated": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ"), "minEdge": MIN_EDGE,
           "matches": matches(results, oos), "results": recent_results(results),
           "groups": {g: list(c.items()) for g, c in bets.GROUPS.items()}, "calibration": calibration(oos), "accuracy": accuracy(oos), "log": practice_log(log)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=0, allow_nan=False))
    print(f"Saved {OUT}: {len(out['matches'])} matches, {len(out['results'])} results, {len(out['log'])} logged bets")
    return out

"""Paper-trading tracker: log picks with the odds you could get, settle them later, measure CLV.

Closing line value (CLV) = your odds x fair closing probability - 1, where the fair closing
probability is the sharp closing price with the margin removed (Shin). Beating the close
consistently is the best early sign of a real edge; profit alone needs hundreds of bets.

Log file: bets/paper_bets.csv (plain CSV, open it in Excel/Sheets any time).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import json

import numpy as np
import pandas as pd

from . import bets
from .data import load_results
from .odds import shin

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "bets" / "paper_bets.csv"
PICKS = ROOT / "reports" / "picks.csv"
COLS = ["logged_at", "date", "league", "home", "away", "pick", "odds", "book", "stake", "model_fair_odds",
        "status", "score", "won", "pnl", "close_odds", "close_fair_odds", "clv"]
PICK_NAMES = {"H": 0, "D": 1, "A": 2}


def fair_odds(row, pick: str) -> float:
    """Our fair price for any bet code, from a picks.csv row."""
    if pick in PICK_NAMES:
        return float(row["fair H/D/A"].split(" / ")[PICK_NAMES[pick]])
    saved = row.get("bets")
    if not isinstance(saved, str):
        raise SystemExit("These picks are from before the new bet types. Update picks first.")
    sel = json.loads(saved)["sel"]
    if pick not in sel:
        raise SystemExit("These picks are from before the new bet types. Update picks first.")
    return round(1 / sel[pick][0], 2)


def closing(r, pick: str) -> tuple[float, float]:
    """(closing odds, fair closing chance) for a bet; NaN where no closing price exists."""
    p = shin(r[[f"close_{x}" for x in "HDA"]].to_numpy(float))
    if pick in PICK_NAMES:
        return float(r[f"close_{pick}"]), p[0][PICK_NAMES[pick]]
    if pick in ("O2.5", "U2.5") and "close_O" in r:
        both = shin(np.array([float(r.close_O), float(r.close_U)]))[0]
        return float(r[f"close_{pick[0]}"]), both[int(pick[0] == "U")]
    return np.nan, bets._from_result(p).get(pick, [np.nan])[0]


def _load() -> pd.DataFrame:
    df = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=COLS)
    return df.astype({c: object for c in ("status", "score", "won", "book")})


def _save(df: pd.DataFrame) -> None:
    LOG.parent.mkdir(exist_ok=True)
    df[COLS].to_csv(LOG, index=False)


def _picks() -> pd.DataFrame:
    if not PICKS.exists():
        raise SystemExit("Run `python -m footy picks` first.")
    p = pd.read_csv(PICKS)
    p[["home", "away"]] = p["match"].str.split(" v ", n=1, expand=True)
    return p


def _year_date(label: str) -> str:
    """picks.csv dates look like 'Sat 12 Dec'; attach the nearest year."""
    today = pd.Timestamp.today().normalize()
    best = None
    for y in (today.year - 1, today.year, today.year + 1):
        d = pd.to_datetime(f"{label} {y}", format="%a %d %b %Y", errors="coerce")
        if pd.notna(d) and (best is None or abs(d - today) < abs(best - today)):
            best = d
    return best.strftime("%Y-%m-%d")


def add(home: str, away: str, pick: str, odds: float, book: str = "", stake: float = 1.0) -> dict:
    pick = pick.upper()
    if pick not in bets.NAMES:
        raise SystemExit(f"pick must be one of {', '.join(bets.NAMES)}")
    p = _picks()
    m = p[(p.home.str.lower() == home.lower()) & (p.away.str.lower() == away.lower())]
    if m.empty:
        m = p[p.home.str.contains(home, case=False, regex=False) & p.away.str.contains(away, case=False, regex=False)]
    if len(m) != 1:
        raise SystemExit(f"Found {len(m)} matches for '{home}' v '{away}' in reports/picks.csv; be more specific.")
    r = m.iloc[0]
    fair = fair_odds(r, pick)
    row = {"logged_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "date": _year_date(r.date), "league": r.league,
           "home": r.home, "away": r.away, "pick": pick, "odds": odds, "book": book, "stake": stake,
           "model_fair_odds": fair, "status": "open"}
    log = _load()
    dup = (log.home == r.home) & (log.away == r.away) & (log.pick == pick) & (log.status == "open")
    if dup.any():
        raise SystemExit("That pick is already logged and open.")
    _save(pd.concat([log, pd.DataFrame([row])], ignore_index=True))
    edge = odds / fair - 1
    print(f"Logged {r.home} v {r.away}: {pick} @ {odds} ({book or 'no book'}), fair {fair:.2f}, edge {edge:+.1%}")
    return row


def add_picks(book: str = "best price", stake: float | None = None) -> int:
    """Log every value pick from the latest picks run at its listed best odds."""
    p = _picks()
    p = p[p.pick.isin(list("HDA"))]
    n = 0
    for _, r in p.iterrows():
        try:
            add(r.home, r.away, r.pick, float(r.odds), book=book,
                stake=float(stake if stake is not None else max(r.stake, 0.0)) or 1.0)
            n += 1
        except SystemExit as e:
            print(f"skip {r.match}: {e}")
    return n


def _close(log: pd.DataFrame, i, won: bool | None) -> None:
    """Mark bet i as finished."""
    b = log.loc[i]
    log.at[i, "status"] = "settled"
    log.at[i, "won"] = "refund" if won is None else won
    log.at[i, "pnl"] = 0.0 if won is None else b.stake * (b.odds - 1) if won else -b.stake


def needs_first(b) -> bool:
    """True for a finished match where only a person can say who scored first."""
    return b["status"] == "open" and str(b["pick"]).startswith("FG") and isinstance(b["score"], str)


def set_first(home: str, away: str, date: str, team: str) -> int:
    """Settle the open first-goal bets on a finished match. team: "1" home or "2" away scored first."""
    if team not in ("1", "2"):
        raise SystemExit("team must be 1 (home) or 2 (away)")
    log, n = _load(), 0
    for i, b in log[(log.home == home) & (log.away == away) & (log.date == date)].iterrows():
        if needs_first(b):
            hg, ag = (int(x) for x in b.score.split("-"))
            _close(log, i, bets.outcome(b.pick, hg, ag, first=team))
            n += 1
    _save(log)
    return n


def settle() -> int:
    """Fill in results and closing odds for open bets whose matches are in the downloaded results."""
    log = _load()
    if log.empty:
        print("No bets logged yet.")
        return 0
    res = load_results()
    n = 0
    for i, b in log[log.status == "open"].iterrows():
        d = pd.Timestamp(b.date)
        m = res[(res.home == b.home) & (res.away == b.away) & (res.date.between(d - pd.Timedelta(days=4),
                                                                              d + pd.Timedelta(days=4)))]
        if m.empty:
            continue
        r = m.iloc[0]
        try:
            won = bets.outcome(b.pick, r.hg, r.ag, *(r.get(c, np.nan) for c in ("hthg", "htag", "hc", "ac")))
        except ValueError:  # half-time score or corners not published yet, or the scores don't show who scored first
            if b.pick.startswith("FG") and pd.notna(r.get("hthg")):
                log.at[i, "score"] = f"{r.hg}-{r.ag}"  # the My bets page then asks who scored first
            continue
        close, fair_p = closing(r, b.pick)
        _close(log, i, won)
        log.at[i, "score"] = f"{r.hg}-{r.ag}"
        log.at[i, "close_odds"] = close
        log.at[i, "close_fair_odds"] = 1 / fair_p if np.isfinite(fair_p) else np.nan
        log.at[i, "clv"] = b.odds * fair_p - 1 if np.isfinite(fair_p) else np.nan
        n += 1
    _save(log)
    print(f"Settled {n} bet(s). Open: {(log.status == 'open').sum()}.")
    return n


def report() -> pd.DataFrame:
    log = _load()
    s = log[log.status == "settled"].copy()
    print(f"Logged bets: {len(log)}  settled: {len(s)}  open: {(log.status == 'open').sum()}")
    if s.empty:
        return s
    for c in ("stake", "pnl", "clv", "odds"):
        s[c] = pd.to_numeric(s[c], errors="coerce")

    def summary(g):
        return pd.Series({"bets": len(g), "staked": g.stake.sum(), "profit": g.pnl.sum(),
                          "roi": g.pnl.sum() / g.stake.sum(), "avg_odds": g.odds.mean(),
                          "avg_clv": g.clv.mean(), "beat_close": (g.clv > 0).mean()})

    overall = summary(s)
    print(f"\nProfit {overall.profit:+.2f} on {overall.staked:.2f} staked (ROI {overall.roi:+.1%}), "
          f"average CLV {overall.avg_clv:+.1%}, beat the close {overall.beat_close:.0%} of the time.")
    if len(s) >= 2:
        se = s.clv.std(ddof=1) / np.sqrt(len(s))
        print(f"CLV 95% range: {overall.avg_clv - 1.96 * se:+.1%} to {overall.avg_clv + 1.96 * se:+.1%}. "
              "If the whole range is above zero after 100+ bets, the edge is probably real.")
    by_book = s.groupby(s.book.fillna("").replace("", "unknown")).apply(summary)
    print("\nBy bookmaker:")
    print(by_book.round(3).to_string())
    print("\nLast 10 settled:")
    print(s.tail(10)[["date", "home", "away", "pick", "odds", "close_fair_odds", "clv", "score", "pnl"]]
          .round(3).to_string(index=False))
    return by_book


def summary() -> dict:
    """Tracker numbers for the dashboard: overall stats, per-bookmaker table, all bets (newest first)."""
    log = _load()
    for c in ("stake", "pnl", "clv", "odds", "model_fair_odds", "close_fair_odds"):
        log[c] = pd.to_numeric(log[c], errors="coerce")
    s = log[log.status == "settled"]
    out = {"logged": len(log), "settled": len(s), "open": int((log.status == "open").sum()),
           "bets": log.iloc[::-1].reset_index(drop=True), "by_book": pd.DataFrame(),
           **dict.fromkeys(["staked", "profit", "roi", "avg_clv", "beat_close", "clv_lo", "clv_hi"], np.nan)}
    if s.empty:
        return out
    staked = s.stake.sum()
    clv = s.clv.dropna()
    out.update({"staked": staked, "profit": s.pnl.sum(), "roi": s.pnl.sum() / staked if staked else np.nan,
                "avg_clv": clv.mean() if len(clv) else np.nan,
                "beat_close": (clv > 0).mean() if len(clv) else np.nan,
                "win_rate": s.won.astype(str).isin(["1", "True", "1.0"]).mean()})
    if len(clv) >= 2:
        se = clv.std(ddof=1) / np.sqrt(len(clv))
        out["clv_lo"], out["clv_hi"] = out["avg_clv"] - 1.96 * se, out["avg_clv"] + 1.96 * se
    g = s.assign(book=s.book.fillna("").replace("", "unknown")).groupby("book")
    out["by_book"] = pd.DataFrame({"bets": g.size(), "profit": g.pnl.sum(), "roi": g.pnl.sum() / g.stake.sum(),
                                   "avg_clv": g.clv.mean()}).reset_index()
    return out

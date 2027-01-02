"""Command line interface.

  python -m footy download            # fetch results, odds and upcoming fixtures
  python -m footy backtest            # walk-forward backtest, writes reports/
  python -m footy picks               # predictions + value picks for upcoming fixtures
  python -m footy markets             # accuracy of goals, half-time, corners and side bets, writes reports/markets.md
  python -m footy check "Arsenal" "Chelsea" 2.10 3.40 3.60   # compare your bookie's odds to fair odds
  python -m footy track add Arsenal Bournemouth D 4.30 --book SportPesa   # paper-trade a pick
  python -m footy track settle && python -m footy track report            # after the games
  python -m footy app                 # all of the above in a phone-friendly dashboard
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # many small fits in parallel processes: avoid thread oversubscription

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from .data import DATA_DIR, LEAGUES, download, load_fixtures, load_results

warnings.filterwarnings("ignore")
REPORTS = Path(__file__).resolve().parent.parent / "reports"
pd.set_option("display.width", 200, "display.max_columns", 30)


def cmd_download(a):
    download()


def cmd_backtest(a):
    df = load_results()
    print(f"{len(df)} matches, seasons {df.season.min()}-{df.season.max()}, leagues {sorted(df.league.unique())}")
    oos = bt.build_oos(df)
    kinds = ("elo", "model_v1", "blend_v1", "model", "market_blend")
    if a.ensemble:
        from .ensemble import build_features, fill_missing
        print("Building ensemble features (bivariate Poisson, negative binomial, Weibull, Massey, Colley, pi, form)."
              " This takes about 5 minutes...")
        start = oos.date.min()
        feats = build_features(df, start)
        oos = fill_missing(oos.join(feats))
        kinds = kinds + ("ensemble", "ensemble_market")
    ev = bt.add_blends(oos, kinds=kinds)
    oos.to_csv(bt.OOS_PATH, index=False)
    REPORTS.mkdir(exist_ok=True)
    scores = bt.score_table(ev)
    lines = [f"# Backtest report\n", f"Out-of-sample matches scored: {len(ev)} "
             f"({ev.date.min():%Y-%m-%d} to {ev.date.max():%Y-%m-%d}).\n",
             "## Accuracy (lower is better)\n", scores.round(4).to_markdown(), "\n",
             "## Betting simulation (quarter Kelly, max 2% stake, one bet per match, odds <= 8)\n",
             "| strategy | price | min edge | bets | ROI | ROI 95% CI | avg CLV | beat close |",
             "|---|---|---|---|---|---|---|---|"]
    strategies = [("model_v1", "Model v1 only (DC+Elo)"), ("model", "Model v3 only (goals + shots + Elo)"),
                  ("blend_v1", "Model v1 + market blend (old app)"), ("market_blend", "Market nudged by v3 (app)"),
                  ("mkt", "Sharp fair odds only (line shopping)")]
    if a.ensemble:
        strategies[4:4] = [("ensemble", "Model v2 only (full ensemble)"), ("ensemble_market", "Model v2 + market")]
    for pre, label in strategies:
        for price in ("b365", "max"):
            for e in (0.02, 0.05):
                s = bt.bet_summary(bt.simulate_bets(ev, pre, price, min_edge=e), n_boot=500)
                if s["bets"] == 0:
                    continue
                lines.append(f"| {label} | {price} | {e:.0%} | {s['bets']} | {s['roi']:+.1%} | "
                             f"{s['roi_95ci'][0]:+.1%} to {s['roi_95ci'][1]:+.1%} | {s['avg_clv']:+.1%} | "
                             f"{s['pct_beat_close']:.0%} |")
                if pre in ("market_blend", "blend_v1") and price == "max":
                    sa = bt.bet_summary(bt.simulate_bets(ev, pre, price, min_edge=e, min_market_edge=0.0), n_boot=500)
                    lines.append(f"| {label}, sharp market must agree (live picks) | {price} | {e:.0%} | {sa['bets']} | "
                                 f"{sa['roi']:+.1%} | {sa['roi_95ci'][0]:+.1%} to {sa['roi_95ci'][1]:+.1%} | "
                                 f"{sa['avg_clv']:+.1%} | {sa['pct_beat_close']:.0%} |")
                if pre == "market_blend" and price == "max" and e == 0.02:
                    bt.simulate_bets(ev, pre, price, min_edge=e).to_csv(REPORTS / "backtest_bets.csv", index=False)
    text = "\n".join(lines) + "\n"
    (REPORTS / "backtest.md").write_text(text)
    print(text)


def make_picks(bankroll: float = 1000.0, min_edge: float = 0.03, oddspapi_key: str = "") -> pd.DataFrame:
    """Predict upcoming fixtures, save reports/picks.csv and return the table.

    If football-data hasn't published the next round, the matches come from OddsPapi (needs a key).
    """
    from .predict import predict_fixtures
    if not bt.oos_ready():
        raise SystemExit("Run `python -m footy backtest` first (it trains the model).")
    oos = pd.read_csv(bt.OOS_PATH, parse_dates=["date"])
    results = load_results()
    fx = load_fixtures()
    fx = fx[fx.date >= pd.Timestamp.today().normalize()]
    if fx.empty and oddspapi_key:
        from . import kenya_odds as ko
        print("The usual match list isn't out yet, so using OddsPapi's.")
        now = results[results.season == results.season.max()]
        teams = {lg: set(g.home) | set(g.away) for lg, g in now.groupby("league")}
        try:
            fx = ko.league_fixtures(oddspapi_key, teams)
        except ko.OddsError as e:
            raise SystemExit(f"Could not get the match list from OddsPapi: {e}")
    if fx.empty:
        raise SystemExit("No upcoming matches for the top-5 leagues are listed yet. Nothing is broken; "
                         "try again later, usually by Friday.")
    out = predict_fixtures(results, fx, oos, bankroll=bankroll, min_edge=min_edge)
    view = pd.DataFrame({
        "date": out.date.dt.strftime("%a %d %b"),
        "league": out.league.map(LEAGUES),
        "match": out.home + " v " + out.away,
        "xG": [f"{b['xg'][0]:.2f}-{b['xg'][1]:.2f}" for b in out.bets],
        "H%": (100 * out.blend_H.fillna(out.model_H)).round(0),
        "D%": (100 * out.blend_D.fillna(out.model_D)).round(0),
        "A%": (100 * out.blend_A.fillna(out.model_A)).round(0),
        "O2.5%": [round(100 * b["sel"]["O2.5"][0]) for b in out.bets],
        "fair H/D/A": [" / ".join(f"{1/p:.2f}" for p in r) for r in
                       out[["blend_H", "blend_D", "blend_A"]].fillna(out[["model_H", "model_D", "model_A"]].rename(
                           columns=lambda c: c.replace("model", "blend"))).to_numpy()],
        "sharp H/D/A": [" / ".join(f"{1/p:.3f}" for p in r) for r in out[["mkt_H", "mkt_D", "mkt_A"]].to_numpy()],
        "pick": out.pick, "odds": out.best_odds, "edge": (100 * out.edge).round(1), "stake": out.stake,
        "bets": [json.dumps(b) for b in out.bets],  # goals, half time and side bets, see footy/bets.py
    })
    REPORTS.mkdir(exist_ok=True)
    view.to_csv(REPORTS / "picks.csv", index=False)
    return view


def cmd_picks(a):
    view = make_picks(a.bankroll, a.min_edge)
    print(view.drop(columns="bets").to_string(index=False))
    print(f"\nSaved reports/picks.csv. Value picks: {(view.pick.fillna('') != '').sum()}. 'odds' is the best price "
          "across the books football-data tracks; check your own bookie's price is at least the fair price before betting.")


def cmd_markets(a):
    from . import bets
    if not bt.oos_ready():
        raise SystemExit("Run `python -m footy backtest` first (it trains the model).")
    text = bets.report(pd.read_csv(bt.OOS_PATH, parse_dates=["date"]))
    (REPORTS / "markets.md").write_text(text)
    print(text)


def cmd_check(a):
    """Price check: is your bookmaker's price above our fair price, and does the sharp market agree?"""
    from .predict import is_value
    out = pd.read_csv(REPORTS / "picks.csv") if (REPORTS / "picks.csv").exists() else None
    if out is None:
        raise SystemExit("Run `python -m footy picks` first.")
    m = out[out.match.str.contains(a.home, case=False) & out.match.str.contains(a.away, case=False)]
    if m.empty:
        raise SystemExit("Match not found in reports/picks.csv")
    r = m.iloc[0]
    fair = [float(x) for x in r["fair H/D/A"].split(" / ")]
    sharp = [float(x) for x in str(r.get("sharp H/D/A", "nan / nan / nan")).split(" / ")]
    for k, f, s, o in zip("HDA", fair, sharp, (a.h, a.d, a.a)):
        edge = o / f - 1
        flag = ("VALUE" if is_value(o, f, s, a.min_edge) else
                "not confirmed by the sharp market" if edge >= a.min_edge else "")
        print(f"{k}: your odds {o:.2f}  fair {f:.2f}  edge {edge:+.1%} {flag}")


def cmd_track(a):
    from . import tracker
    if a.action == "add":
        if len(a.args) < 4:
            raise SystemExit('usage: footy track add HOME AWAY PICK(H, D, A, 1X, O2.5, GG, HT1 ...) ODDS [--book NAME] [--stake N]')
        tracker.add(a.args[0], a.args[1], a.args[2], float(a.args[3]), book=a.book or "", stake=a.stake or 1.0)
    elif a.action == "add-picks":
        n = tracker.add_picks(book=a.book or "best price", stake=a.stake)
        print(f"Logged {n} pick(s).")
    elif a.action == "settle":
        tracker.settle()
    elif a.action == "report":
        tracker.report()


def cmd_app(a):
    from .web import serve
    serve(port=a.port, phone=a.phone and not a.local, open_browser=not a.no_browser)


def cmd_export_web(a):
    from .export_web import export
    export(a.log, a.previous)


def main(argv=None):
    p = argparse.ArgumentParser(prog="footy")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download").set_defaults(fn=cmd_download)
    btp = sub.add_parser("backtest")
    btp.add_argument("--ensemble", action="store_true",
                     help="also test the extra penaltyblog models, ratings and form features (slower)")
    btp.set_defaults(fn=cmd_backtest)
    sub.add_parser("markets", help="how accurate the goals, half-time, corners and side bets are").set_defaults(fn=cmd_markets)
    pk = sub.add_parser("picks")
    pk.add_argument("--bankroll", type=float, default=1000.0)
    pk.add_argument("--min-edge", type=float, default=0.03)
    pk.set_defaults(fn=cmd_picks)
    ck = sub.add_parser("check")
    for n in ("home", "away"):
        ck.add_argument(n)
    for n in ("h", "d", "a"):
        ck.add_argument(n, type=float)
    ck.add_argument("--min-edge", type=float, default=0.03)
    ck.set_defaults(fn=cmd_check)
    tr = sub.add_parser("track", help="paper-trading log: add | add-picks | settle | report")
    tr.add_argument("action", choices=["add", "add-picks", "settle", "report"])
    tr.add_argument("args", nargs="*")
    tr.add_argument("--book")
    tr.add_argument("--stake", type=float)
    tr.set_defaults(fn=cmd_track)
    ap = sub.add_parser("app", help="phone-friendly dashboard in your browser")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--phone", action="store_true",
                    help="also open it to phones on your Wi-Fi (anyone on that Wi-Fi can then see it, "
                         "including your saved API key)")
    ap.add_argument("--local", action="store_true", help="only this computer (the default)")
    ap.add_argument("--no-browser", action="store_true")
    ap.set_defaults(fn=cmd_app)
    ew = sub.add_parser("export-web", help="write webpage/data.json for the shareable web page")
    ew.add_argument("--log", help="practice-bet CSV to show as the track record")
    ew.add_argument("--previous", help="data.json now on the page; keeps its finished matches for a week")
    ew.set_defaults(fn=cmd_export_web)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

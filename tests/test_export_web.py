import json

import pandas as pd

from footy import bets, export_web as ew


def test_practice_log_is_json_safe_for_open_bets(tmp_path):
    f = tmp_path / "log.csv"
    pd.DataFrame([{"date": "2026-12-26", "home": "A", "away": "B", "pick": "H", "odds": 2.1, "stake": 1.0,
                   "status": "open", "score": None, "pnl": None, "clv": None}]).to_csv(f, index=False)
    log = ew.practice_log(str(f))
    json.dumps(log, allow_nan=False)
    assert log[0]["pnl"] is None and log[0]["score"] is None
    assert ew.practice_log(None) == []


def test_recent_results_has_outcome_and_fair_closing_odds():
    r = pd.DataFrame([{"date": pd.Timestamp("2026-12-20"), "home": "A", "away": "B", "hg": 2, "ag": 0, "result": 0,
                       "close_H": 2.0, "close_D": 3.5, "close_A": 4.0},
                      {"date": pd.Timestamp("2026-12-20"), "home": "C", "away": "D", "hg": 0, "ag": 1, "result": 2,
                       "close_H": float("nan"), "close_D": 3.5, "close_A": 4.0}])
    a, b = ew.recent_results(r)
    assert a["result"] == "H" and a["score"] == "2-0"
    assert a["close"][0] > 2.0 and abs(sum(1 / x for x in a["close"]) - 1) < 0.01
    assert b["result"] == "A"
    json.dumps([a, b], allow_nan=False)


def _played(rows):
    return pd.DataFrame([{"date": pd.Timestamp(d), "home": h, "away": a, "hg": x, "ag": y, "hst": 4, "ast": 2, "hc": 6, "ac": 3,
                          "season": s} for d, h, a, x, y, s in rows])


def test_background_uses_only_earlier_matches():
    d = _played([("2026-04-01", "B", "A", 0, 3, "2526"), ("2026-09-01", "A", "C", 2, 1, "2627"),
                 ("2026-09-08", "D", "B", 1, 1, "2627"), ("2026-10-01", "A", "B", 5, 0, "2627")])
    b = ew.background(d, "A", "B", "2026-10-01")
    json.dumps(b, allow_nan=False)
    assert [g["score"] for g in b["form"][0]] == ["2-1", "0-3"]  # newest first, and not the match itself
    assert [g["date"] for g in b["meetings"]] == ["2026-04-01"]
    home, away = b["stats"]
    assert home["played"] == 1 and home["scored"] == 2 and home["corners"] == 6 and home["venue"] == [1, 0, 0]
    assert away["scored"] == 1 and away["corners"] == 3 and away["both"] == 1 and away["venue"] == [0, 1, 0]
    assert ew.background(d, "New", "Team", "2026-10-01")["stats"] == [None, None]


def test_kept_matches_were_predicted_before_kickoff(tmp_path):
    def m(home, ko, **k):
        return {"date": ko[:10], "home": home, "away": "Z", "kickoff": ko, **k}
    f = tmp_path / "old.json"
    f.write_text(json.dumps({"updated": "2027-01-01T12:00Z", "matches": [
        m("fine", "2027-01-01T20:00Z"), m("late", "2027-01-01T11:00Z"), m("future", "2027-01-03T20:00Z"),
        m("again", "2027-01-01T20:00Z"), m("older", "2026-12-30T20:00Z", predicted="2026-12-30T09:00Z"),
        m("too old", "2026-12-20T20:00Z", predicted="2026-12-20T09:00Z")]}))
    # "again" has started: its chances from before kick-off win over today's. "future" has not: today's win.
    got = ew.kept(str(f), [m("again", "2027-01-01T20:00Z"), m("future", "2027-01-03T20:00Z")], pd.Timestamp("2027-01-02T10:00Z"))
    assert [x["home"] for x in got] == ["fine", "again", "older"]
    assert got[0]["predicted"] == "2027-01-01T12:00Z" and got[2]["predicted"] == "2026-12-30T09:00Z"
    assert ew.kept(None, [], pd.Timestamp("2027-01-02T10:00Z")) == []


def test_every_list_button_has_an_accuracy_figure_and_real_codes():
    known = {a[0] for a in bets.ANSWERS} | {"Exact full-time score", ew.SUREST}
    for name, answer, codes in ew.LIST:
        assert answer in known and set(codes) <= set(bets.NAMES), name

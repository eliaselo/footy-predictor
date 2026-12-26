import json

import pandas as pd

from footy import export_web as ew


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

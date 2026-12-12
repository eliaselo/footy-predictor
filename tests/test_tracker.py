import numpy as np
import pandas as pd

from footy import tracker


def test_add_settle_report(tmp_path, monkeypatch):
    picks = pd.DataFrame({"date": ["Sat 06 Dec"], "league": ["Premier League"], "match": ["Arsenal v Chelsea"],
                          "fair H/D/A": ["2.00 / 3.60 / 4.00"], "pick": ["H"], "odds": [2.2], "stake": [10.0]})
    pp = tmp_path / "picks.csv"
    picks.to_csv(pp, index=False)
    monkeypatch.setattr(tracker, "PICKS", pp)
    monkeypatch.setattr(tracker, "LOG", tmp_path / "bets.csv")
    monkeypatch.setattr(tracker, "_year_date", lambda s: "2026-12-06")
    results = pd.DataFrame({"date": [pd.Timestamp("2026-12-06")], "home": ["Arsenal"], "away": ["Chelsea"],
                            "hg": [2], "ag": [1], "result": [0],
                            "close_H": [1.95], "close_D": [3.7], "close_A": [4.2]})
    monkeypatch.setattr(tracker, "load_results", lambda: results)

    tracker.add("arsenal", "chelsea", "h", 2.10, book="TestBook", stake=5)
    assert tracker.settle() == 1
    log = pd.read_csv(tmp_path / "bets.csv")
    row = log.iloc[0]
    assert row.status == "settled" and bool(row.won) and np.isclose(row.pnl, 5 * 1.10)
    assert row.clv > 0  # 2.10 beats a fair close of a bit over 1.95
    assert not tracker.report().empty

import pandas as pd

from footy import tracker, web


def _setup(tmp_path, monkeypatch):
    picks = pd.DataFrame({"date": ["Sat 06 Dec"], "league": ["Premier League"], "match": ["Arsenal v Chelsea"],
                          "xG": ["1.6-1.0"], "H%": [50.0], "D%": [28.0], "A%": [22.0], "O2.5%": [52.0],
                          "fair H/D/A": ["2.00 / 3.60 / 4.50"], "pick": ["H"], "odds": [2.2], "edge": [10.0],
                          "stake": [10.0]})
    pp = tmp_path / "picks.csv"
    picks.to_csv(pp, index=False)
    monkeypatch.setattr(tracker, "PICKS", pp)
    monkeypatch.setattr(tracker, "LOG", tmp_path / "bets.csv")
    monkeypatch.setattr(tracker, "_year_date", lambda s: "2026-12-06")
    monkeypatch.setattr(web, "SETTINGS", tmp_path / "settings.json")
    results = pd.DataFrame({"date": [pd.Timestamp("2026-12-06")], "home": ["Arsenal"], "away": ["Chelsea"],
                            "hg": [2], "ag": [1], "result": [0],
                            "close_H": [1.95], "close_D": [3.7], "close_A": [4.2]})
    monkeypatch.setattr(tracker, "load_results", lambda: results)
    return web.app.test_client()


def test_pages_check_log_settle(tmp_path, monkeypatch):
    c = _setup(tmp_path, monkeypatch)
    assert b"Arsenal" in c.get("/").data
    assert b"Arsenal" in c.get("/?value=1").data
    r = c.get("/match?m=Arsenal%20v%20Chelsea&H=2.15&D=3.3&A=&book=Betika")
    assert r.status_code == 200 and b"VALUE" in r.data and b"no value" in r.data
    r = c.post("/log", data={"m": "Arsenal v Chelsea", "pick": "H", "odds": "2.15", "book": "Betika"})
    assert r.status_code == 302
    assert b"open" in c.get("/bets").data
    # duplicate is refused with a message, not a crash
    r = c.post("/log", data={"m": "Arsenal v Chelsea", "pick": "H", "odds": "2.15", "book": "Betika"})
    assert r.status_code == 302 and "err=1" in r.location
    tracker.settle()
    page = c.get("/bets").data
    assert b"Too early to judge" in page and b"Betika" in page and b"won" in page
    assert c.get("/update").status_code == 200
    c.post("/settings", data={"bankroll": "500", "min_edge": "5", "book": "Odibets"})
    st = web.settings()
    assert (st["bankroll"], st["min_edge"], st["book"], st["auto_books"]) == (500.0, 0.05, "Odibets", [])


def test_no_picks_yet(tmp_path, monkeypatch):
    c = _setup(tmp_path, monkeypatch)
    monkeypatch.setattr(tracker, "PICKS", tmp_path / "missing.csv")
    assert b"No picks yet" in c.get("/").data
    assert b"No paper bets yet" in c.get("/bets").data


def test_dashboard_is_local_only_unless_phone_asked():
    from unittest import mock
    from footy import cli, web
    for argv, host in ((["app", "--no-browser"], "127.0.0.1"),
                       (["app", "--no-browser", "--phone"], "0.0.0.0")):
        with mock.patch.object(web.app, "run") as run, mock.patch.object(web, "lan_ip", return_value=None):
            cli.main(argv)
        assert run.call_args.kwargs["host"] == host

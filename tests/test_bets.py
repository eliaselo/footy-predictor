import json

import numpy as np
import pandas as pd
import pytest

from footy import bets, markets as mk, tracker, web

P = np.array([[0.50, 0.27, 0.23], [0.115, 0.193, 0.692], [0.36, 0.31, 0.33]])
OVER = np.array([0.55, 0.61, 0.40])


def _history(n=3000, seed=0):
    """Past matches whose goals really follow the scoreline tables, with 44% of goals before half time."""
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([9, 5, 6], n)
    over = rng.uniform(0.42, 0.66, n)
    lh, la, _ = mk.fit_grid(p, over)
    h1, a1 = rng.poisson(0.44 * lh), rng.poisson(0.44 * la)
    hg, ag = h1 + rng.poisson(0.56 * lh), a1 + rng.poisson(0.56 * la)
    return pd.DataFrame({"mkt_H": p[:, 0], "mkt_D": p[:, 1], "mkt_A": p[:, 2], "mkt_O": over, "gs_over25": over,
                         "sh_over25": over, "hg": hg, "ag": ag, "hthg": h1.astype(float), "htag": a1.astype(float)})


@pytest.fixture(scope="module")
def side():
    return mk.SideMarkets().fit(_history())


def test_score_table_reproduces_the_known_chances():
    lh, la, m = mk.fit_grid(P, OVER)
    assert np.allclose(m.sum((1, 2)), 1)
    got = np.column_stack([mk._sum(m, x) for x in (mk._HOME, mk._DRAW, mk._AWAY)])
    assert np.allclose(got, P, atol=1e-6) and np.allclose(mk._sum(m, mk._OVER), OVER, atol=1e-6)
    assert lh[0] > la[0] and la[1] > lh[1]


def test_half_time_share_is_learned(side):
    assert abs(side.half.home - 0.44) < 0.03 and abs(side.half.away - 0.44) < 0.03


def test_all_bets_agree_with_each_other(side):
    fx = pd.DataFrame({"mkt_O": OVER, "mkt_D": P[:, 1], "gs_over25": OVER, "sh_over25": OVER})
    out = side.predict(fx, P)
    for i, c in enumerate(bets.cards(P, P, out)):
        s = {k: v[0] for k, v in c["sel"].items()}
        assert set(s) == set(bets.NAMES)
        assert abs(s["1X"] - s["H"] - s["D"]) < 1e-3 and abs(s["O2.5"] - OVER[i]) < 1e-3
        for a, b in (("GG", "NG"), ("O1.5", "U1.5"), ("HTO0.5", "HTU0.5"), ("DNB1", "DNB2")):
            assert abs(s[a] + s[b] - 1) < 1e-3
        assert abs(s["HT1"] + s["HTX"] + s["HT2"] - 1) < 1e-3
        assert s["O1.5"] > s["O2.5"] > s["O3.5"] and s["HTX"] > s["D"]
        assert c["sel"]["GG"][1] is None and c["sel"]["HTX"][1] is None  # no sharp price, so never value
        json.dumps(c, allow_nan=False)


def test_works_without_an_over_under_price(side):
    fx = pd.DataFrame({"mkt_D": P[:, 1], "gs_over25": OVER, "sh_over25": OVER})
    out = side.predict(fx, P)
    c = bets.cards(P, np.full_like(P, np.nan), out)[0]["sel"]
    assert 0.3 < c["O2.5"][0] < 0.8 and c["O2.5"][1] is None and c["1X"][1] is None


@pytest.mark.parametrize("code,score,half,want", [
    ("1X", (1, 1), (0, 0), True), ("12", (1, 1), (0, 0), False), ("X2", (0, 1), (0, 0), True),
    ("DNB1", (1, 1), (0, 0), None), ("DNB1", (2, 1), (0, 0), True), ("DNB2", (2, 1), (0, 0), False),
    ("GG", (2, 1), (0, 0), True), ("NG", (2, 0), (0, 0), True), ("O2.5", (2, 1), (0, 0), True),
    ("U2.5", (2, 1), (0, 0), False), ("U3.5", (2, 1), (0, 0), True), ("HT1", (1, 3), (1, 0), True),
    ("HTX", (3, 0), (0, 0), True), ("HT2", (3, 1), (0, 1), True), ("HTO0.5", (3, 1), (0, 0), False),
    ("HTU1.5", (3, 1), (1, 0), True), ("A", (0, 1), (0, 0), True)])
def test_settling(code, score, half, want):
    assert bets.outcome(code, *score, *half) is want


def test_half_time_bet_waits_for_the_half_time_score():
    with pytest.raises(ValueError):
        bets.outcome("HTX", 1, 0)


def _dashboard(tmp_path, monkeypatch, side, score=(1, 1, 0.0, 0.0)):
    out = side.predict(pd.DataFrame({"mkt_O": OVER[:1], "mkt_D": P[:1, 1], "gs_over25": OVER[:1], "sh_over25": OVER[:1]}), P[:1])
    pd.DataFrame({"date": ["Sat 06 Dec"], "league": ["Premier League"], "match": ["Arsenal v Chelsea"], "xG": ["1.6-1.0"],
                  "H%": [50.0], "D%": [27.0], "A%": [23.0], "O2.5%": [55.0], "fair H/D/A": ["2.00 / 3.70 / 4.35"],
                  "sharp H/D/A": ["2.000 / 3.700 / 4.350"], "pick": [""], "odds": [np.nan], "edge": [np.nan], "stake": [0.0],
                  "bets": [json.dumps(bets.cards(P[:1], P[:1], out)[0])]}).to_csv(tmp_path / "picks.csv", index=False)
    monkeypatch.setattr(tracker, "PICKS", tmp_path / "picks.csv")
    monkeypatch.setattr(tracker, "LOG", tmp_path / "bets.csv")
    monkeypatch.setattr(tracker, "_year_date", lambda s: "2026-12-06")
    monkeypatch.setattr(web, "SETTINGS", tmp_path / "settings.json")
    hg, ag, h1, a1 = score
    res = pd.DataFrame({"date": [pd.Timestamp("2026-12-06")], "home": ["Arsenal"], "away": ["Chelsea"], "hg": [hg], "ag": [ag],
                        "hthg": [h1], "htag": [a1], "result": [1], "close_H": [1.95], "close_D": [3.7], "close_A": [4.2],
                        "close_O": [1.8], "close_U": [2.05]})
    monkeypatch.setattr(tracker, "load_results", lambda: res)
    return web.app.test_client()


def test_dashboard_prices_logs_and_settles_side_bets(tmp_path, monkeypatch, side):
    c = _dashboard(tmp_path, monkeypatch, side)
    url = "/match?m=Arsenal%20v%20Chelsea"
    first = c.get(url).data
    assert b"Goals and half time" in first and b"Home win or draw" in first
    assert b">VALUE<" in c.get(url + "&bet=1X&price=1.40").data           # fair 1.30, sharp agrees
    assert b"nothing to confirm it" in c.get(url + "&bet=GG&price=5").data  # no sharp price: never value
    assert b">VALUE<" not in c.get(url + "&bet=GG&price=5").data
    assert c.get(url + "&bet=nonsense&price=abc").status_code == 200
    for code in ("1X", "DNB1", "GG", "O2.5", "HTX"):
        r = c.post("/log", data={"m": "Arsenal v Chelsea", "pick": code, "odds": "1.50", "book": "Other"})
        assert "err=1" not in r.location
    assert tracker.settle() == 5
    log = pd.read_csv(tmp_path / "bets.csv").set_index("pick")
    assert log.pnl.to_dict() == {"1X": 0.5, "DNB1": 0.0, "GG": 0.5, "O2.5": -1.0, "HTX": 0.5}
    assert np.isfinite(log.clv[["1X", "DNB1", "O2.5"]].astype(float)).all() and log.clv[["GG", "HTX"]].isna().all()
    assert b"refunded" in c.get("/bets").data


def test_half_time_bet_stays_open_without_half_time_score(tmp_path, monkeypatch, side):
    _dashboard(tmp_path, monkeypatch, side, score=(1, 1, np.nan, np.nan))
    tracker.add("Arsenal", "Chelsea", "HTX", 2.2)
    assert tracker.settle() == 0


def test_old_picks_file_asks_for_an_update(tmp_path, monkeypatch, side):
    c = _dashboard(tmp_path, monkeypatch, side)
    pd.read_csv(tracker.PICKS).drop(columns="bets").to_csv(tracker.PICKS, index=False)
    assert b"after the next" in c.get("/match?m=Arsenal%20v%20Chelsea&bet=1X&price=1.4").data
    with pytest.raises(SystemExit, match="Update picks"):
        tracker.add("Arsenal", "Chelsea", "1X", 1.4)

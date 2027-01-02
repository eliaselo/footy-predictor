import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from footy import bets, corners, markets as mk, tracker, web

CORNERS = {"cr_league": np.log(10), "cr_total": [0.15, 0.0, -0.15], "cr_share": [0.6, 0.0, -0.6]}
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
    share = rng.normal(0.2, 0.3, n)
    total = rng.normal(0, 0.1, n)
    q = 1 / (1 + np.exp(-share))
    mu = 10 * np.exp(total)
    return pd.DataFrame({"mkt_H": p[:, 0], "mkt_D": p[:, 1], "mkt_A": p[:, 2], "mkt_O": over, "gs_over25": over,
                         "cr_league": np.log(10) + rng.normal(0, 0.02, n), "cr_total": total, "cr_share": share,
                         "hc": rng.poisson(mu * q).astype(float), "ac": rng.poisson(mu * (1 - q)).astype(float),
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
    fx = pd.DataFrame({"mkt_O": OVER, "mkt_D": P[:, 1], "gs_over25": OVER, "sh_over25": OVER, **CORNERS})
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
    assert not any(k.startswith("CR") for k in c)  # no corner history: those bets are left out, not guessed
    assert 0.3 < c["O2.5"][0] < 0.8 and c["O2.5"][1] is None and c["1X"][1] is None


@pytest.mark.parametrize("code,score,half,want", [
    ("1X", (1, 1), (0, 0), True), ("12", (1, 1), (0, 0), False), ("X2", (0, 1), (0, 0), True),
    ("DNB1", (1, 1), (0, 0), None), ("DNB1", (2, 1), (0, 0), True), ("DNB2", (2, 1), (0, 0), False),
    ("GG", (2, 1), (0, 0), True), ("NG", (2, 0), (0, 0), True), ("O2.5", (2, 1), (0, 0), True),
    ("U2.5", (2, 1), (0, 0), False), ("U3.5", (2, 1), (0, 0), True), ("HT1", (1, 3), (1, 0), True),
    ("HTX", (3, 0), (0, 0), True), ("HT2", (3, 1), (0, 1), True), ("HTO0.5", (3, 1), (0, 0), False),
    ("HTU1.5", (3, 1), (1, 0), True), ("A", (0, 1), (0, 0), True),
    ("HF12", (1, 2), (1, 0), True), ("HFX1", (1, 0), (1, 0), False), ("ODD", (2, 1), (0, 0), True), ("EVEN", (0, 0), (0, 0), True),
    ("HTGG", (2, 1), (1, 1), True), ("HTNG", (2, 1), (2, 0), True), ("H_O2.5", (2, 1), (0, 0), True), ("H_U2.5", (2, 1), (0, 0), False),
    ("D_GG", (1, 1), (0, 0), True), ("A_NG", (0, 2), (0, 0), True), ("WE1Y", (1, 3), (1, 0), True), ("WE1Y", (2, 3), (0, 2), True),
    ("WE2N", (1, 1), (0, 0), True), ("T1O1.5", (2, 0), (0, 0), True), ("T2U0.5", (2, 0), (0, 0), True), ("WN1Y", (2, 0), (0, 0), True),
    ("WN2N", (0, 0), (0, 0), True), ("MG1B1", (2, 1), (0, 0), True), ("MG2B2", (0, 1), (0, 0), False), ("MGX", (2, 2), (0, 0), True),
    ("MH2", (2, 1), (1, 0), True), ("MHX", (2, 0), (1, 0), True), ("CS2-1", (2, 1), (0, 0), True), ("CSO", (4, 0), (0, 0), True)])
def test_settling(code, score, half, want):
    assert bets.outcome(code, *score, *half) is want


@pytest.mark.parametrize("code", ["HTX", "HF11", "WE1Y", "MH1"])
def test_half_time_bet_waits_for_the_half_time_score(code):
    with pytest.raises(ValueError):
        bets.outcome(code, 1, 0)


def test_options_of_each_bet_type_add_up(side):
    out = side.predict(pd.DataFrame({"mkt_O": OVER, "mkt_D": P[:, 1], "gs_over25": OVER, "sh_over25": OVER}), P)
    full, half = out["full"].reshape(3, -1), out["half"].reshape(3, -1)
    assert np.allclose(out["paths"] @ mk._BY_FULL, full, atol=1e-9) and np.allclose(out["paths"] @ mk._BY_HALF, half, atol=1e-4)
    ours, known = bets.chances(P, P, out)
    for g in ("Half-time / full time", "Result and total goals (2.5)", "Result and both teams to score", "Winning margin",
              "Half with most goals", "Correct score", "Odd or even total"):
        assert np.allclose(sum(ours[c] for c in bets.GROUPS[g]), 1, atol=2e-3), g
    assert np.allclose(ours["H_O2.5"] + ours["H_U2.5"], P[:, 0], atol=1e-3)
    assert np.allclose(ours["H_GG"] + ours["D_GG"] + ours["A_GG"], ours["GG"], atol=1e-3)
    assert np.allclose(ours["HF11"] + ours["HF1X"] + ours["HF12"], ours["HT1"], atol=1e-3)
    assert np.allclose(ours["MGX"], P[:, 1], atol=1e-3) and (ours["WE1Y"] > ours["HT1"]).all()
    assert (ours["HF11"] > P[:, 0] * ours["HT1"]).all()  # leading at the break makes winning more likely
    assert set(known) == {"H", "D", "A", "1X", "12", "X2", "DNB1", "DNB2", "O2.5", "U2.5"}


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_web_page_settles_every_bet_like_the_app():
    page = (Path(__file__).parent.parent / "webpage" / "index.html").read_text()
    fn = re.search(r"^function outcome\(c,r,first\).*?^const played", page, re.S | re.M)[0].removesuffix("const played")
    rows = [x for x in mk.PATHS.tolist() if max(x) <= 4]
    js = (f"const D={{groups:{json.dumps({g: list(c.items()) for g, c in bets.GROUPS.items()})}}};{fn}"
          f"console.log(JSON.stringify({json.dumps(rows)}.map(([p,q,h,a])=>{json.dumps(list(bets.NAMES))}"
          ".map(c=>{const r={score:h+'-'+a,half:p+'-'+q,corners:(h+p)+'-'+(a+1)};"
          "return ['',1,2].map(f=>{const o=outcome(c,r,f&&String(f));return o===undefined?'wait':o})}))))")
    got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)

    def app(c, p, q, h, a, first):
        try:
            return bets.outcome(c, h, a, p, q, h + p, a + 1, first)
        except ValueError:
            return "wait"

    assert got == [[[app(c, *r, f) for f in (None, "1", "2")] for c in bets.NAMES] for r in rows]


@pytest.mark.parametrize("code,score,half,corner,first,want", [
    ("FG1", (2, 0), (0, 0), None, None, True), ("FG2", (2, 1), (0, 1), None, None, True), ("FGX", (0, 0), (0, 0), None, None, True),
    ("FGX", (2, 1), (1, 1), None, None, False), ("FG1", (2, 1), (1, 1), None, "1", True), ("FG1", (2, 1), (1, 1), None, "2", False),
    ("FG1", (1, 0), (np.nan, np.nan), None, None, True), ("FG1", (0, 2), (0, 0), None, "1", False),
    ("CRO9.5", (0, 0), (0, 0), (6, 4), None, True), ("CRU9.5", (0, 0), (0, 0), (6, 4), None, False),
    ("CR1", (0, 3), (0, 0), (6, 4), None, True), ("CRX", (1, 0), (0, 0), (5, 5), None, True), ("CR2", (1, 0), (0, 0), (5, 5), None, False)])
def test_settling_first_goal_and_corners(code, score, half, corner, first, want):
    assert bets.outcome(code, *score, *half, *(corner or (np.nan, np.nan)), first=first) is want


@pytest.mark.parametrize("code,half", [("FG1", (1, 1)), ("FG2", (0, 0)), ("FG1", (np.nan, np.nan)), ("CRO9.5", (0, 0))])
def test_unknown_first_goal_or_corners_waits(code, half):
    with pytest.raises(ValueError):
        bets.outcome(code, 2, 1, *half)


def test_first_goal_chances_match_goals_falling_in_random_order(side):
    fx = pd.DataFrame({"mkt_O": OVER, "mkt_D": P[:, 1], "gs_over25": OVER, "sh_over25": OVER})
    out = side.predict(fx, P)
    ours = bets.chances(P, P, out)[0]
    assert np.allclose(ours["FG1"] + ours["FGX"] + ours["FG2"], 1, atol=1e-3)
    assert np.allclose(ours["FGX"], ours["U0.5"], atol=1e-3)
    lh, la = out["xg"].T
    assert np.allclose(ours["FG1"], lh / (lh + la) * (1 - ours["FGX"]), atol=0.02)
    assert bets.first_goal(2, 1, 0, 0) == (2 / 3, 0.0, 1 / 3)


def test_corner_chances_follow_the_teams(side):
    fx = pd.DataFrame({"mkt_O": OVER, "mkt_D": P[:, 1], "gs_over25": OVER, "sh_over25": OVER, **CORNERS})
    c = side.predict(fx, P)["corners"]
    assert np.allclose(c["CR1"] + c["CRX"] + c["CR2"], 1) and np.allclose(c["CRO9.5"] + c["CRU9.5"], 1)
    assert c["CRO9.5"][0] > c["CRO9.5"][1] > c["CRO9.5"][2] and c["CR1"][0] > c["CR1"][1] > c["CR1"][2]
    assert c["CRO7.5"][0] > c["CRO9.5"][0] > c["CRO12.5"][0]
    # On average the chances match how often each thing really happened.
    h = _history(seed=1)
    c = side.corners.predict(h, h[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(), h.mkt_O.to_numpy())
    for code, real in (("CRO9.5", h.hc + h.ac > 9.5), ("CR1", h.hc > h.ac), ("CRX", h.hc == h.ac)):
        assert abs(c[code].mean() - real.mean()) < 0.03, code


def _played(hc, ac, day="2026-01-10"):
    return {"league": "E0", "date": pd.Timestamp(day), "home": "A", "away": "B", "hc": hc, "ac": ac}


def test_corner_rates_never_use_the_match_itself_or_later_ones():
    rng = np.random.default_rng(0)
    past = pd.DataFrame([_played(*rng.poisson(5, 2).astype(float), d) for d in pd.date_range("2024-01-01", periods=300)])
    a = corners.rates(pd.concat([past, pd.DataFrame([_played(20.0, 0.0), _played(0.0, 9.0, "2026-02-01")])], ignore_index=True))
    b = corners.rates(pd.concat([past, pd.DataFrame([_played(1.0, 9.0), _played(5.0, 5.0, "2026-02-01")])], ignore_index=True))
    assert np.allclose(a.iloc[300], b.iloc[300]) and not np.allclose(a.iloc[301], b.iloc[301])
    nxt = corners.fixture_rates(past, pd.DataFrame([_played(1.0, 9.0)]).drop(columns=["hc", "ac"]))
    assert np.allclose(nxt.iloc[0], a.iloc[300])
    assert corners.rates(past.drop(columns=["hc", "ac"])).isna().all(axis=None)


def _dashboard(tmp_path, monkeypatch, side, score=(1, 1, 0.0, 0.0)):
    out = side.predict(pd.DataFrame({"mkt_O": OVER[:1], "mkt_D": P[:1, 1], "gs_over25": OVER[:1], "sh_over25": OVER[:1],
                                     **{k: np.ravel(v)[:1] for k, v in CORNERS.items()}}), P[:1])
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
                        "hthg": [h1], "htag": [a1], "hc": [7.0], "ac": [4.0], "result": [1], "close_H": [1.95], "close_D": [3.7], "close_A": [4.2],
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


def test_dashboard_asks_who_scored_first_only_when_the_scores_do_not_show_it(tmp_path, monkeypatch, side):
    c = _dashboard(tmp_path, monkeypatch, side)  # 0-0 at half time, 1-1 at the end
    for code in ("FG1", "FG2", "FGX", "CRO9.5", "CR2"):
        assert "err=1" not in c.post("/log", data={"m": "Arsenal v Chelsea", "pick": code, "odds": "2", "book": "Other"}).location
    assert b"Which team was it" not in c.get("/bets").data
    assert tracker.settle() == 3
    assert b"Which team was it" in c.get("/bets").data
    form = {"home": "Arsenal", "away": "Chelsea", "date": "2026-12-06"}
    assert "err=1" in c.post("/first", data={**form, "team": "x"}).location
    c.post("/first", data={**form, "team": "2"})
    log = pd.read_csv(tmp_path / "bets.csv").set_index("pick")
    assert log.pnl.to_dict() == {"FG1": -1.0, "FG2": 1.0, "FGX": -1.0, "CRO9.5": 1.0, "CR2": -1.0}
    assert (log.status == "settled").all() and b"Which team was it" not in c.get("/bets").data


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

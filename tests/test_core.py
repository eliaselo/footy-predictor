import numpy as np
import pandas as pd

from footy import dixon_coles as dc
from footy.metrics import log_loss, rps
from footy.odds import shin


def test_shin_sums_to_one_and_removes_margin():
    p = shin(np.array([[2.0, 3.4, 3.8]]))[0]
    assert abs(p.sum() - 1) < 1e-9
    assert np.all(p < 1 / np.array([2.0, 3.4, 3.8]))


def test_dc_recovers_stronger_team():
    rng = np.random.default_rng(0)
    rows = []
    d0 = pd.Timestamp("2024-01-01")
    teams = ["A", "B", "C", "D"]
    strength = {"A": 0.5, "B": 0.0, "C": 0.0, "D": -0.5}
    for i in range(600):
        h, a = rng.choice(teams, 2, replace=False)
        lh = np.exp(0.3 + 0.2 + strength[h] - strength[a] * 0.5)
        la = np.exp(0.3 + strength[a] - strength[h] * 0.5)
        rows.append({"date": d0 + pd.Timedelta(days=i), "home": h, "away": a,
                     "hg": rng.poisson(lh), "ag": rng.poisson(la)})
    m = pd.DataFrame(rows)
    params = dc.fit(m, as_of=m.date.max() + pd.Timedelta(days=1), ridge=0.1)
    p = dc.predict(params, "A", "D")
    assert p["dc_H"] > 0.6
    assert abs(p["dc_H"] + p["dc_D"] + p["dc_A"] - 1) < 1e-9


def test_metrics_perfect_and_uniform():
    y = np.array([0, 1, 2])
    uni = np.full((3, 3), 1 / 3)
    assert abs(log_loss(uni, y) - np.log(3)) < 1e-9
    assert rps(np.eye(3), y) == 0


def test_simulate_bets_needs_sharp_market_to_agree():
    from footy.backtest import simulate_bets
    row = {"date": pd.Timestamp("2026-01-01"), "league": "E0", "season": "2526", "home": "A", "away": "B",
           "result": 0, "close_H": 0.5, "close_D": 0.25, "close_A": 0.25,
           # model likes H (0.55 * 2.0 = +10% edge), but the sharp market's fair H is 0.52 -> +4% at 2.0
           "m_H": 0.55, "m_D": 0.2, "m_A": 0.25, "mkt_H": 0.52, "mkt_D": 0.23, "mkt_A": 0.25,
           "max_H": 2.0, "max_D": 3.0, "max_A": 3.5}
    ev = pd.DataFrame([row])
    assert len(simulate_bets(ev, "m", "max", min_edge=0.03)) == 1
    assert len(simulate_bets(ev, "m", "max", min_edge=0.03, min_market_edge=0.0)) == 1
    ev.loc[0, "mkt_H"] = 0.45  # sharp market says 2.0 is a poor price for H: no bet
    assert simulate_bets(ev, "m", "max", min_edge=0.03, min_market_edge=0.0).empty
    assert len(simulate_bets(ev, "m", "max", min_edge=0.03)) == 1

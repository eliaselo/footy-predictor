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

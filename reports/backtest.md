# Backtest report

Out-of-sample matches scored: 13202 (2019-08-09 to 2026-12-21).

## Accuracy (lower is better)

|                                  |   log_loss |   brier |    rps |
|:---------------------------------|-----------:|--------:|-------:|
| Elo only                         |     0.9918 |  0.5911 | 0.2022 |
| Dixon-Coles (raw)                |     0.9906 |  0.5904 | 0.2021 |
| Model v1: DC+Elo blend           |     0.9894 |  0.5896 | 0.2017 |
| Model v3: goals + shots + Elo    |     0.9844 |  0.5863 | 0.2002 |
| Market (opening, Shin)           |     0.9721 |  0.5778 | 0.1963 |
| Model v1 + market                |     0.9731 |  0.5783 | 0.1965 |
| Market, nudged by model v3 (app) |     0.9719 |  0.5777 | 0.1963 |
| Market (closing, Shin)           |     0.9696 |  0.5762 | 0.1956 |


## Betting simulation (quarter Kelly, max 2% stake, one bet per match, odds <= 8)

| strategy | price | min edge | bets | ROI | ROI 95% CI | avg CLV | beat close |
|---|---|---|---|---|---|---|---|
| Model v1 only (DC+Elo) | b365 | 2% | 9376 | -10.4% | -13.7% to -6.9% | -6.3% | 22% |
| Model v1 only (DC+Elo) | b365 | 5% | 7516 | -11.0% | -14.6% to -7.2% | -6.5% | 22% |
| Model v1 only (DC+Elo) | max | 2% | 11925 | -5.8% | -8.9% to -3.0% | -1.4% | 43% |
| Model v1 only (DC+Elo) | max | 5% | 10309 | -6.2% | -9.4% to -2.7% | -1.5% | 43% |
| Model v3 only (goals + shots + Elo) | b365 | 2% | 8854 | -9.3% | -12.5% to -6.1% | -5.3% | 25% |
| Model v3 only (goals + shots + Elo) | b365 | 5% | 6734 | -9.9% | -13.6% to -6.2% | -5.4% | 25% |
| Model v3 only (goals + shots + Elo) | max | 2% | 11854 | -4.9% | -7.7% to -2.2% | -0.6% | 49% |
| Model v3 only (goals + shots + Elo) | max | 5% | 9894 | -5.5% | -8.3% to -2.4% | -0.5% | 49% |
| Model v1 + market blend (old app) | b365 | 2% | 4534 | -1.1% | -6.0% to +3.5% | -3.0% | 30% |
| Model v1 + market blend (old app) | b365 | 5% | 2051 | -0.9% | -6.7% to +5.5% | -3.0% | 32% |
| Model v1 + market blend (old app) | max | 2% | 10397 | +2.5% | -0.5% to +5.7% | +1.1% | 59% |
| Model v1 + market blend (old app), sharp market must agree (live picks) | max | 2% | 5538 | +2.4% | -1.5% to +6.4% | +2.3% | 67% |
| Model v1 + market blend (old app) | max | 5% | 6613 | +1.7% | -2.0% to +5.8% | +1.5% | 61% |
| Model v1 + market blend (old app), sharp market must agree (live picks) | max | 5% | 3938 | +2.4% | -2.5% to +6.9% | +2.7% | 69% |
| Market nudged by v3 (app) | b365 | 2% | 491 | +18.3% | +0.4% to +34.4% | -0.8% | 48% |
| Market nudged by v3 (app) | b365 | 5% | 83 | +44.1% | +2.4% to +89.7% | -0.4% | 51% |
| Market nudged by v3 (app) | max | 2% | 5531 | +3.0% | -0.6% to +6.8% | +1.9% | 63% |
| Market nudged by v3 (app), sharp market must agree (live picks) | max | 2% | 4433 | +3.6% | -0.8% to +7.9% | +2.5% | 67% |
| Market nudged by v3 (app) | max | 5% | 1172 | +6.7% | -2.3% to +15.8% | +3.6% | 69% |
| Market nudged by v3 (app), sharp market must agree (live picks) | max | 5% | 1069 | +5.1% | -5.3% to +16.7% | +4.1% | 72% |
| Sharp fair odds only (line shopping) | b365 | 2% | 178 | +12.3% | -16.5% to +41.2% | +0.6% | 54% |
| Sharp fair odds only (line shopping) | b365 | 5% | 32 | +16.2% | -51.5% to +103.8% | -2.6% | 38% |
| Sharp fair odds only (line shopping) | max | 2% | 3236 | +3.4% | -2.0% to +8.6% | +3.2% | 69% |
| Sharp fair odds only (line shopping) | max | 5% | 538 | +7.2% | -7.2% to +22.2% | +5.3% | 71% |

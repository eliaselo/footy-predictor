# Backtest report

Out-of-sample matches scored: 13115 (2019-08-09 to 2026-12-07).

## Accuracy (lower is better)

|                        |   log_loss |   brier |    rps |
|:-----------------------|-----------:|--------:|-------:|
| Elo only               |     0.9919 |  0.5911 | 0.2022 |
| Dixon-Coles (raw)      |     0.9906 |  0.5904 | 0.2021 |
| Model: DC+Elo blend    |     0.9894 |  0.5896 | 0.2017 |
| Market (opening, Shin) |     0.9721 |  0.5778 | 0.1963 |
| Model+market blend     |     0.9731 |  0.5783 | 0.1964 |
| Market (closing, Shin) |     0.9696 |  0.5762 | 0.1956 |


## Betting simulation (quarter Kelly, max 2% stake, one bet per match, odds <= 8)

| strategy | price | min edge | bets | ROI | ROI 95% CI | avg CLV | beat close |
|---|---|---|---|---|---|---|---|
| Model only (DC+Elo) | b365 | 2% | 9334 | -10.6% | -13.8% to -7.4% | -6.3% | 22% |
| Model only (DC+Elo) | b365 | 5% | 7466 | -11.2% | -15.0% to -7.6% | -6.6% | 22% |
| Model only (DC+Elo) | max | 2% | 11860 | -6.0% | -9.0% to -3.1% | -1.4% | 43% |
| Model only (DC+Elo) | max | 5% | 10262 | -6.5% | -9.7% to -3.5% | -1.5% | 43% |
| Model+market blend | b365 | 2% | 4612 | -1.4% | -6.0% to +2.8% | -3.1% | 29% |
| Model+market blend | b365 | 5% | 2109 | -0.9% | -7.6% to +5.8% | -3.0% | 32% |
| Model+market blend | max | 2% | 10367 | +2.6% | -0.8% to +5.7% | +1.1% | 59% |
| Model+market blend | max | 5% | 6724 | +1.9% | -1.7% to +6.0% | +1.5% | 61% |
| Sharp fair odds only (line shopping) | b365 | 2% | 177 | +12.8% | -19.3% to +42.9% | +0.6% | 54% |
| Sharp fair odds only (line shopping) | b365 | 5% | 32 | +16.2% | -51.5% to +103.8% | -2.6% | 38% |
| Sharp fair odds only (line shopping) | max | 2% | 3233 | +3.4% | -1.3% to +8.8% | +3.2% | 69% |
| Sharp fair odds only (line shopping) | max | 5% | 538 | +7.2% | -7.2% to +22.2% | +5.3% | 71% |

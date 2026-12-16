# Backtest report

Out-of-sample matches scored: 13163 (2019-08-09 to 2026-12-14).

## Accuracy (lower is better)

|                        |   log_loss |   brier |    rps |
|:-----------------------|-----------:|--------:|-------:|
| Elo only               |     0.9922 |  0.5914 | 0.2023 |
| Dixon-Coles (raw)      |     0.9909 |  0.5906 | 0.2022 |
| Model v1: DC+Elo blend |     0.9897 |  0.5899 | 0.2017 |
| Market (opening, Shin) |     0.9725 |  0.5781 | 0.1964 |
| Model v1 + market      |     0.9735 |  0.5786 | 0.1966 |
| Market (closing, Shin) |     0.97   |  0.5765 | 0.1957 |


## Betting simulation (quarter Kelly, max 2% stake, one bet per match, odds <= 8)

| strategy | price | min edge | bets | ROI | ROI 95% CI | avg CLV | beat close |
|---|---|---|---|---|---|---|---|
| Model v1 only (DC+Elo) | b365 | 2% | 9349 | -10.4% | -13.7% to -7.3% | -6.3% | 22% |
| Model v1 only (DC+Elo) | b365 | 5% | 7491 | -11.0% | -14.6% to -7.1% | -6.5% | 22% |
| Model v1 only (DC+Elo) | max | 2% | 11894 | -5.9% | -9.1% to -2.5% | -1.4% | 43% |
| Model v1 only (DC+Elo) | max | 5% | 10284 | -6.3% | -9.5% to -3.2% | -1.5% | 43% |
| Model v1 + market blend | b365 | 2% | 4522 | -1.1% | -5.8% to +3.3% | -3.0% | 30% |
| Model v1 + market blend | b365 | 5% | 2048 | -0.8% | -7.5% to +6.1% | -3.0% | 32% |
| Model v1 + market blend | max | 2% | 10376 | +2.5% | -0.4% to +5.4% | +1.1% | 59% |
| Model v1 + market blend, sharp market must agree (live picks) | max | 2% | 5535 | +2.4% | -1.5% to +6.7% | +2.3% | 67% |
| Model v1 + market blend | max | 5% | 6604 | +1.7% | -2.4% to +5.5% | +1.5% | 61% |
| Model v1 + market blend, sharp market must agree (live picks) | max | 5% | 3936 | +2.4% | -2.1% to +7.4% | +2.7% | 69% |
| Sharp fair odds only (line shopping) | b365 | 2% | 178 | +12.3% | -16.5% to +41.2% | +0.6% | 54% |
| Sharp fair odds only (line shopping) | b365 | 5% | 32 | +16.2% | -51.5% to +103.8% | -2.6% | 38% |
| Sharp fair odds only (line shopping) | max | 2% | 3235 | +3.4% | -2.3% to +8.7% | +3.2% | 69% |
| Sharp fair odds only (line shopping) | max | 5% | 538 | +7.2% | -7.2% to +22.2% | +5.3% | 71% |

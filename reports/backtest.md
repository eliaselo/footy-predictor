# Backtest report

Out-of-sample matches scored: 13115 (2019-08-09 to 2026-12-07).

## Accuracy (lower is better)

|                         |   log_loss |   brier |    rps |
|:------------------------|-----------:|--------:|-------:|
| Elo only                |     0.9919 |  0.5911 | 0.2022 |
| Dixon-Coles (raw)       |     0.9906 |  0.5904 | 0.2021 |
| Bivariate Poisson (raw) |     0.9979 |  0.5929 | 0.2032 |
| Negative binomial (raw) |     0.996  |  0.5925 | 0.2029 |
| Weibull copula (raw)    |     1.0016 |  0.5945 | 0.2039 |
| Model v1: DC+Elo blend  |     0.9894 |  0.5896 | 0.2017 |
| Model v2: full ensemble |     0.9888 |  0.5885 | 0.2008 |
| Market (opening, Shin)  |     0.9721 |  0.5778 | 0.1963 |
| Model v1 + market       |     0.9731 |  0.5783 | 0.1965 |
| Model v2 + market       |     0.9782 |  0.5811 | 0.1974 |
| Market (closing, Shin)  |     0.9696 |  0.5762 | 0.1956 |


## Betting simulation (quarter Kelly, max 2% stake, one bet per match, odds <= 8)

| strategy | price | min edge | bets | ROI | ROI 95% CI | avg CLV | beat close |
|---|---|---|---|---|---|---|---|
| Model v1 only (DC+Elo) | b365 | 2% | 9326 | -10.5% | -13.9% to -7.4% | -6.3% | 22% |
| Model v1 only (DC+Elo) | b365 | 5% | 7475 | -11.2% | -14.9% to -7.8% | -6.5% | 22% |
| Model v1 only (DC+Elo) | max | 2% | 11861 | -5.9% | -9.0% to -3.0% | -1.4% | 43% |
| Model v1 only (DC+Elo) | max | 5% | 10263 | -6.4% | -9.6% to -3.5% | -1.5% | 43% |
| Model v1 + market blend | b365 | 2% | 4507 | -1.0% | -5.9% to +3.5% | -3.0% | 30% |
| Model v1 + market blend | b365 | 5% | 2044 | -0.8% | -7.6% to +5.6% | -3.0% | 32% |
| Model v1 + market blend | max | 2% | 10346 | +2.5% | -0.4% to +5.5% | +1.1% | 59% |
| Model v1 + market blend | max | 5% | 6591 | +1.8% | -1.7% to +5.5% | +1.5% | 61% |
| Model v2 only (full ensemble) | b365 | 2% | 9411 | -9.1% | -12.0% to -6.6% | -5.3% | 24% |
| Model v2 only (full ensemble) | b365 | 5% | 7423 | -10.0% | -13.4% to -6.7% | -5.4% | 24% |
| Model v2 only (full ensemble) | max | 2% | 11945 | -4.3% | -7.1% to -1.6% | -0.5% | 48% |
| Model v2 only (full ensemble) | max | 5% | 10328 | -4.8% | -7.5% to -1.9% | -0.5% | 48% |
| Model v2 + market | b365 | 2% | 6935 | -2.5% | -6.2% to +1.0% | -3.9% | 26% |
| Model v2 + market | b365 | 5% | 4567 | -2.4% | -7.3% to +1.8% | -3.9% | 27% |
| Model v2 + market | max | 2% | 11016 | -0.0% | -3.0% to +3.0% | +0.6% | 55% |
| Model v2 + market | max | 5% | 8437 | +0.7% | -2.9% to +4.1% | +0.8% | 56% |
| Sharp fair odds only (line shopping) | b365 | 2% | 177 | +12.8% | -19.3% to +42.9% | +0.6% | 54% |
| Sharp fair odds only (line shopping) | b365 | 5% | 32 | +16.2% | -51.5% to +103.8% | -2.6% | 38% |
| Sharp fair odds only (line shopping) | max | 2% | 3233 | +3.4% | -1.3% to +8.8% | +3.2% | 69% |
| Sharp fair odds only (line shopping) | max | 5% | 538 | +7.2% | -7.2% to +22.2% | +5.3% | 71% |

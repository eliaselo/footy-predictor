# footy: football match prediction and value finder (personal use)

Predicts the result, goals, half time, corners, first team to score, double chance, draw no bet and both teams to score for the top 5 European leagues
(Premier League, La Liga, Bundesliga, Serie A, Ligue 1), compares them with
bookmaker odds, and flags bets where the price is higher than the fair price.

Everything is tested walk-forward: each prediction only uses matches played
before it, so the backtest numbers are what you would actually have seen.

## Dashboard (easiest way to use it)

A simple app in your web browser that works on your phone. No typing commands.

**Start it:** double-click `start-dashboard.bat` (Windows) or `start-dashboard.command` (Mac).
The first time it installs everything, which takes a few minutes. Or from a terminal: `python -m footy app`.

It opens in your browser at `http://localhost:8000`. Keep the window on the computer open while you use it.

By default only this computer can open it, because the Settings page shows your OddsPapi key and anyone
on the same Wi-Fi could otherwise read it. To use it from your phone too, start it with
`python -m footy app --phone` (or add `--phone` to the last-but-one line of the start-dashboard file). It
then also prints an address like `http://192.168.x.x:8000` to type into your phone's browser (the phone
must be on the same Wi-Fi; allow Python through the firewall if Windows asks). Only do this on a Wi-Fi
you trust, such as your home network.

**Weekly routine**

1. **Update** tab → *Update picks* (Friday or Saturday morning). First time about 1 to 2 minutes.
2. **Picks** tab → value picks with our fair odds. Tap a match, type the odds your bookie
   (SportPesa, Betika, ...) shows and tap *Check value*. Tap *Log paper bet* for any you would take.
3. After the weekend (Monday or Tuesday): **My bets** → *Settle finished games*. You get average CLV,
   % of bets that beat the closing price, simulated profit and a per-bookmaker table, plus a plain
   verdict once you have 100+ bets.

**Goals, half time and other bet types**

Open a match to see the likeliest full-time and half-time scores, then our chance and fair odds for **every option** in
21 bet types: both teams to score, double chance, total goals, half-time result and goals, half-time/full-time, odd or
even, draw no bet, result with goals, win either half, team goals, winning margin, correct score, first team
to score, total corners, most corners and more. Pick a bet,
type the odds you see and tap *Check this bet*; it can be logged as a paper bet and settles by itself. Draw no bet is
refunded on a draw. For first team to score, the app asks you who it was when the scores alone don't show it. Only double chance, draw no bet and over/under 2.5 have a sharp price to compare with, so the other
extra bets are never marked as value.
Accuracy on unseen seasons: [reports/markets.md](reports/markets.md) (`python -m footy markets` rebuilds it).

**Automatic bookmaker odds (optional, free)**

The app can fetch 1X2 odds from Betika, Mozzart and SportyBet (also Betway, 22Bet, 1xBet) through
[OddsPapi](https://oddspapi.io), so you don't type them. One-time setup: sign up free at oddspapi.io, copy your
API key, then paste it under **Update → Settings → OddsPapi key** and tap *Save*. After that, *Update picks* also
fetches odds, and *Get bookmaker odds now* refreshes them.

- Each match card shows the best price per outcome and a green **VALUE at Betika** badge when a book pays at
  least your minimum edge above our fair odds and also beats the sharp market's own fair odds (the same two-source
  rule the picks use). Open the match and tap any price to log it as a paper bet.
- Free plan: 250 requests a month. A fetch costs 1 + one per bookmaker (4 with the default three), refetches within
  2 hours reuse the saved copy, and the app stops at 240 so you never run out mid-month.
- If football-data.co.uk hasn't listed the next round yet (usually until Friday), *Update picks* takes the league
  matches from OddsPapi instead, with Pinnacle's prices as the market side of our fair odds. That costs 1 extra
  request. Matches without a Pinnacle price are left out, because the model alone isn't accurate enough.
- If a bookmaker or the service fails, the others still show and you can always type odds by hand.
- SportPesa, Odibets and Ethiopian bookmakers aren't covered by any odds service, so type those by hand.
- Odds are saved in `bets/kenya_odds.json`; the code is `footy/kenya_odds.py`.

Paper bets go in `bets/paper_bets.csv`, the same log the `track` commands use. Settings (bankroll,
minimum edge, usual bookmaker) are on the Update tab. `python -m footy app --phone` opens it to
your Wi-Fi; `--port 8080` changes the port.

## Web page version (open it on any computer)

`webpage/index.html` is a practice-only page with a match list by day (likeliest outcome and its chance, for the
bet type you choose), team form and past meetings, the same fair odds, odds check and practice bets, plus the track record. It needs no install. `python -m footy download && python -m footy export-web --log paper-log/paper_bets.csv`
writes its numbers to `webpage/data.json` (run `backtest` once first), then both files are published together. It
never reads the settings file, so the OddsPapi key can't end up in it. Add `--previous <the page's current data.json>` to
keep last week's finished matches, so the page shows which predictions came true.

## Quick start (command line)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m footy download      # ~10 seasons of results + odds + upcoming fixtures (football-data.co.uk)
python -m footy backtest      # ~30 s, writes reports/backtest.md and trains the blend weights
pip install --no-deps penaltyblog && pip install tqdm pulp fsspec networkx plotly matplotlib   # only for --ensemble
python -m footy backtest --ensemble   # ~6 min, also tests the extra models below
python -m footy picks         # this week's predictions and value picks -> reports/picks.csv
python -m footy check Arsenal Bournemouth 1.75 4.30 5.50   # compare YOUR bookie's H/D/A odds with fair odds
```

### Paper trading (do this before staking real money)

```bash
python -m footy track add Arsenal Bournemouth D 4.30 --book SportPesa   # log a pick at the odds YOU can get
python -m footy track add-picks                                         # or log every value pick at its listed best price
# after the games:
python -m footy download && python -m footy track settle               # fills in scores and closing odds
python -m footy track report                                            # profit, ROI, average CLV, % beating the close
```

The log is `bets/paper_bets.csv` (open it in Excel or Google Sheets). Stakes are
units, no money involved. CLV compares your odds with the sharp closing price
after removing the margin: if your average CLV stays above zero over 100-200
bets, the edge is probably real. Profit alone needs far more bets to mean anything.

Run `download` then `picks` before each round. Run `backtest` again every few weeks.
Options: `picks --bankroll 5000 --min-edge 0.05`.

## How it works

| Piece | File | What it does |
|---|---|---|
| Data | `footy/data.py` | football-data.co.uk CSVs: results, opening and closing odds (Pinnacle, else Betfair exchange, else average), Bet365 and best price |
| Fair odds | `footy/odds.py` | Shin's method removes the bookmaker margin (better than simple normalising for favourite-longshot bias) |
| Dixon-Coles | `footy/dixon_coles.py` | Poisson goals model with attack/defence ratings, home advantage, low-score correction, exponential time decay (half-life about a year), ridge shrinkage |
| Goals + shots ratings | `footy/ratings.py` | Two more Dixon-Coles fits per league: goals with a long memory, and shots turned into expected goals with a short memory. Second divisions are included so promoted teams are rated on real matches |
| Elo | `footy/elo.py` | Goal-difference Elo, season-to-season regression, promoted teams start below average |
| Blend + calibration | `footy/blend.py` | Multinomial logistic regression on log-probabilities (a log-linear pool). Trained only on earlier seasons' out-of-sample predictions. The app's final number starts from the sharp market's fair odds and lets the ratings nudge them |
| Goals, half time, side bets | `footy/markets.py`, `footy/bets.py` | Finds the expected goals that reproduce the app's result chances and the sharp over/under 2.5 price, builds one table of scorelines, and reads every bet from it. Half time uses the share of goals scored before the break, learned from past seasons, and a joined half-time and full-time table covers bets that need both |
| Corners | `footy/corners.py` | Each team's recent corners won and given away against its league's average, plus the market's favourite and expected goals, feed a negative binomial for the total and a beta-binomial for which team takes more. Half-time corners aren't in our data |
| Extra models (optional) | `footy/ensemble.py` | From the open-source [penaltyblog](https://github.com/martineastwood/penaltyblog) library: bivariate Poisson, negative binomial, Weibull copula goal models; Massey, Colley and pi ratings. Plus recent-form features (goals, shots, shots on target, points), an idea borrowed from mhaythornthwaite/Football_Prediction_Project (MIT) |
| Backtest | `footy/backtest.py` | Weekly refits, log loss / Brier / RPS, value-bet simulation with quarter Kelly (max 2% stake), ROI with bootstrap CI, closing line value (CLV) |

## Upgrade of 26 Dec 2026 (model v3)

The app now uses the goals + shots ratings and the market-anchored blend. The model alone went from 0.9894 to 0.9844
log loss, and the number the app shows from 0.9731 to 0.9719 (market 0.9721). It names the right result 53.7% of the
time. Details, rejected ideas and the realistic ceiling: [reports/research_2026-12-26.md](reports/research_2026-12-26.md).
After updating the code, run `download` and `backtest` once (or tap Update picks, which retrains by itself).

The section below describes the earlier versions (v1 and v2).

## Honest results (Aug 2019 to Dec 2026, 13,115 matches)

Full table: [reports/backtest.md](reports/backtest.md).

**Accuracy** (lower is better):

| | log loss | RPS |
|---|---|---|
| Elo only | 0.992 | 0.202 |
| Dixon-Coles | 0.991 | 0.202 |
| Our model (DC + Elo blend) | 0.989 | 0.202 |
| Bookmaker opening odds | **0.972** | **0.196** |
| Model + market blend | 0.973 | 0.196 |
| Bookmaker closing odds | 0.970 | 0.196 |

**Adding more models (Dec 2026, `--ensemble`)**

| | log loss | RPS |
|---|---|---|
| Model v1 (DC + Elo) | 0.9894 | 0.2017 |
| Model v2 (+ bivariate Poisson, negative binomial, Weibull, Massey, Colley, pi, form) | 0.9888 | 0.2008 |
| Bookmaker opening odds | **0.9721** | **0.1963** |
| Model v2 + market | 0.9782 | 0.1974 |

The bigger ensemble is a little more accurate than v1 (and its raw bets lose
less: -9% instead of -11% at Bet365), but the gap to the market barely moves,
and blending it with the market is *worse* than the market alone. The extra
goal models are near-copies of Dixon-Coles, so they add little new information.
`picks` therefore did not adopt it.

**What this means**

1. The statistical model on its own is clearly less accurate than the betting
   market. Betting it blind at Bet365 prices lost about 11% of stakes, with
   a 95% interval that stays well below zero. Do not bet the raw model.
2. Blending model and market gives probabilities as good as the market, but
   not better. At Bet365 prices the blend still lost slightly (about -1%).
3. The only strategy with positive closing line value was taking **the best
   available price** when it beat the sharp market's fair price: +2.6% ROI and +1.1% CLV for the blend,
   +3.4% ROI and +3.2% CLV for pure "sharp fair odds vs best price" line shopping.
   The ROI intervals still include zero, and "best price across all books" is
   optimistic (stale prices, limits, books you can't use).

**Bottom line:** there is no proven edge from the model itself. The realistic
edge comes from price shopping: finding a bookmaker (for example a local
Kenyan one) whose price is above the fair price this tool calculates. Use
`footy check` with your bookie's odds for that, keep stakes small, and log
every bet with the closing odds. If your average CLV is positive after
100-200 bets, you have an edge. If not, stop.

## Next steps (from the research plan)

- Asian handicap
- xG-based ratings (Understat/FBref) instead of goals only
- Lineup/injury adjustments close to kickoff
- Add Kenyan bookmaker odds as the bet price automatically

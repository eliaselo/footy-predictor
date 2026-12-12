#!/usr/bin/env bash
# Automatic paper trading, run by a weekly scheduled task in the cloud (no money involved).
#   scripts/auto_week.sh log      Friday: download data, make picks, paper-log every value pick at its best price
#   scripts/auto_week.sh settle   Wednesday: download results, settle open bets, print the report
# The running log is kept in paper-log/paper_bets.csv (committed to git so it survives between runs).
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:?usage: auto_week.sh log|settle}"

if [ ! -d .venv ]; then python3 -m venv .venv; fi
. .venv/bin/activate
pip install -q -r requirements.txt

mkdir -p bets paper-log
[ -f paper-log/paper_bets.csv ] && cp paper-log/paper_bets.csv bets/paper_bets.csv

python -m footy download
case "$mode" in
  log)
    [ -f data/oos_predictions.csv ] || python -m footy backtest > /dev/null
    python -m footy picks
    python -m footy track add-picks --from-date "${FROM_DATE:-$(date -u +%F)}"
    ;;
  settle)
    python -m footy track settle
    ;;
  *) echo "unknown mode $mode"; exit 2 ;;
esac
python -m footy track report
[ -f bets/paper_bets.csv ] && cp bets/paper_bets.csv paper-log/paper_bets.csv

"""Phone-friendly dashboard: picks, odds checker, paper-bet tracker and update buttons.

  python -m footy app            # then open the address it prints, on this computer or your phone

Runs on your own computer only. Your phone must be on the same Wi-Fi to open it.
"""
from __future__ import annotations

import contextlib
import io
import json
import socket
import threading
import traceback
import webbrowser
from datetime import datetime
from urllib.parse import quote

import numpy as np
import pandas as pd
from flask import Flask, redirect, render_template_string, request, url_for

from . import backtest as bt
from . import kenya_odds as ko
from .bets import GROUPS, NAMES
from . import tracker
from .data import download
from .predict import is_value

SETTINGS = tracker.ROOT / "bets" / "settings.json"
DEFAULTS = {"bankroll": 1000.0, "min_edge": 0.03, "book": "SportPesa", "oddspapi_key": "",
            "auto_books": list(ko.DEFAULT_BOOKS)}
BOOKS = ["SportPesa", "Betika", "Odibets", "Mozzart", "Betway", "SportyBet", "22Bet", "1xBet", "Other"]
OUTCOMES = NAMES  # H, D, A and every side bet, see footy/bets.py

app = Flask(__name__)


# ---------------------------------------------------------------- helpers

def settings() -> dict:
    s = dict(DEFAULTS)
    if SETTINGS.exists():
        with contextlib.suppress(Exception):
            s.update(json.loads(SETTINGS.read_text()))
    s["auto_books"] = [b for b in s["auto_books"] or [] if b in ko.BOOKS]   # drop books no longer offered
    return s


def save_settings(**kw) -> None:
    s = settings()
    s.update(kw)
    SETTINGS.parent.mkdir(exist_ok=True)
    SETTINGS.write_text(json.dumps(s, indent=1))


def load_picks() -> pd.DataFrame | None:
    if not tracker.PICKS.exists():
        return None
    p = pd.read_csv(tracker.PICKS)
    p[["home", "away"]] = p["match"].str.split(" v ", n=1, expand=True)
    p["pick"] = p["pick"].fillna("")
    fair = p["fair H/D/A"].str.split(" / ", expand=True).astype(float)
    p["fair_H"], p["fair_D"], p["fair_A"] = fair[0], fair[1], fair[2]
    # Picks saved before this column existed have no sharp price, so nothing turns green until the next update.
    sharp = (p["sharp H/D/A"].str.split(" / ", expand=True).astype(float) if "sharp H/D/A" in p
             else pd.DataFrame(np.nan, index=p.index, columns=range(3)))
    p["sharp_H"], p["sharp_D"], p["sharp_A"] = sharp[0], sharp[1], sharp[2]
    # Goals, half time and side bets; None for picks saved before these existed.
    p["extra"] = [json.loads(b) if isinstance(b, str) else None for b in p["bets"]] if "bets" in p else None
    return p


def picks_updated() -> str:
    if not tracker.PICKS.exists():
        return ""
    return datetime.fromtimestamp(tracker.PICKS.stat().st_mtime).strftime("%a %d %b, %H:%M")


def num(x, default=np.nan) -> float:
    try:
        v = float(str(x).replace(",", "."))
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- background jobs

class Job:
    """One long task at a time (download/backtest/settle), run in a thread so the phone page doesn't time out."""

    def __init__(self):
        self.lock = threading.Lock()
        self.name, self.log, self.running, self.ok, self.finished = "", "", False, None, None

    def start(self, name: str, fn) -> bool:
        with self.lock:
            if self.running:
                return False
            self.name, self.log, self.running, self.ok, self.finished = name, "", True, None, None
        threading.Thread(target=self._run, args=(fn,), daemon=True).start()
        return True

    def _run(self, fn):
        buf = _Tee(self)
        ok = True
        try:
            with contextlib.redirect_stdout(buf):
                fn()
        except SystemExit as e:
            ok = False
            self.log += f"\n{e}\n"
        except Exception:  # noqa: BLE001
            ok = False
            self.log += "\n" + traceback.format_exc()
        self.ok, self.running, self.finished = ok, False, datetime.now().strftime("%H:%M")


class _Tee(io.TextIOBase):
    def __init__(self, job):
        self.job = job

    def write(self, s):
        self.job.log += s
        return len(s)


JOB = Job()


def job_update_picks():
    s = settings()
    print("Downloading latest results, odds and fixtures...")
    download()
    if not bt.oos_ready():
        print("\nFirst run or model upgrade: training on past seasons (a few minutes)...")
        from .cli import cmd_backtest
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_backtest(type("A", (), {"ensemble": False})())
        print("Training done.")
    print("\nPredicting upcoming matches...")
    from .cli import make_picks
    view = make_picks(s["bankroll"], s["min_edge"], s.get("oddspapi_key", ""))
    print(f"Done: {len(view)} matches, {(view.pick.fillna('') != '').sum()} value picks.")
    if s.get("oddspapi_key"):
        print("\nGetting bookmaker odds...")
        _fetch_odds(force=False)


def _fetch_odds(force: bool):
    s = settings()
    p = load_picks()
    if p is None:
        raise SystemExit("Update picks first.")
    try:
        ko.refresh(s.get("oddspapi_key", ""), p[["match", "home", "away", "league"]].to_dict("records"),
                   s.get("auto_books"), force=force)
    except ko.OddsError as e:
        print(f"Bookmaker odds not updated: {e}\nYou can still type odds by hand on each match.")


def job_odds():
    _fetch_odds(force=True)


def job_settle():
    print("Downloading latest results and closing odds...")
    download()
    print()
    tracker.settle()


def job_retrain():
    from .cli import cmd_backtest
    print("Retraining on all past seasons (a few minutes)...")
    with contextlib.redirect_stdout(io.StringIO()):
        cmd_backtest(type("A", (), {"ensemble": False})())
    print("Done. Now tap 'Update picks'.")


JOBS = {"picks": ("Update picks", job_update_picks), "settle": ("Settle finished games", job_settle),
        "retrain": ("Retrain model", job_retrain), "odds": ("Get bookmaker odds", job_odds)}


# ---------------------------------------------------------------- pages

BASE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{% if refresh %}<meta http-equiv="refresh" content="3">{% endif %}
<title>Footy picks</title>
<style>
:root{--bg:#f4f5f2;--card:#fff;--ink:#1b1f1d;--mute:#6b736e;--line:#e2e5e0;--green:#13795b;--greenbg:#e3f3ec;
--red:#b3261e;--redbg:#fbe9e7;--amber:#8a5a00;--amberbg:#fff3d6}
*{box-sizing:border-box}body{margin:0;font:16px/1.45 -apple-system,system-ui,Segoe UI,Roboto,sans-serif;
background:var(--bg);color:var(--ink)}
header{position:sticky;top:0;z-index:5;background:#123c30;color:#fff;padding:10px 14px 0}
header h1{font-size:18px;margin:0 0 8px}nav{display:flex;gap:4px}
nav a{flex:1;text-align:center;color:#cfe3da;text-decoration:none;padding:9px 4px;font-size:15px;
border-bottom:3px solid transparent}nav a.on{color:#fff;border-color:#5fd3a6;font-weight:600}
main{max-width:640px;margin:0 auto;padding:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin:0 0 10px}
.mute{color:var(--mute);font-size:14px}.small{font-size:13px}
.row{display:flex;justify-content:space-between;align-items:center;gap:8px}
.teams{font-weight:600;font-size:17px}
.bar{display:flex;height:8px;border-radius:4px;overflow:hidden;margin:8px 0 4px}
.bar span:nth-child(1){background:#2f7d63}.bar span:nth-child(2){background:#b9c2bc}.bar span:nth-child(3){background:#355c9a}
.three{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;text-align:center}
.three div{background:var(--bg);border-radius:8px;padding:6px 2px}
.three b{display:block;font-size:17px}
.badge{display:inline-block;padding:3px 9px;border-radius:99px;font-size:13px;font-weight:600}
.value{background:var(--greenbg);color:var(--green)}.bad{background:var(--redbg);color:var(--red)}
.warn{background:var(--amberbg);color:var(--amber)}
a.btn,button{display:block;width:100%;text-align:center;border:0;border-radius:10px;padding:13px;font-size:16px;
font-weight:600;background:#13795b;color:#fff;text-decoration:none;cursor:pointer;margin-top:8px}
button.ghost,a.ghost{background:#fff;color:#13795b;border:1.5px solid #13795b}
button:disabled{opacity:.5}
input,select{width:100%;font-size:17px;padding:10px;border:1px solid #c9cfca;border-radius:8px;background:#fff}
label{font-size:13px;color:var(--mute);display:block;margin:6px 0 3px}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:8px}.stats .card{margin:0}
.stats b{font-size:22px;display:block}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:6px 4px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--mute);font-weight:500}td.r,th.r{text-align:right}
pre{white-space:pre-wrap;font-size:12px;background:#111;color:#d6e4dc;padding:10px;border-radius:8px;max-height:60vh;overflow:auto}
h2{font-size:17px;margin:18px 0 8px}.flash{border-left:4px solid var(--green)}
.flash.err{border-left-color:var(--red)}
.pos{color:var(--green)}.neg{color:var(--red)}
details summary{cursor:pointer;color:var(--mute);font-size:14px}
</style></head><body>
<header><h1>⚽ Footy value picks</h1><nav>
<a href="/" class="{{'on' if tab=='picks'}}">Picks</a>
<a href="/bets" class="{{'on' if tab=='bets'}}">My bets</a>
<a href="/update" class="{{'on' if tab=='update'}}">Update{% if job.running %} ⏳{% endif %}</a>
</nav></header><main>
{% if msg %}<div class="card flash {{'err' if err}}">{{ msg }}</div>{% endif %}
{{ body|safe }}
</main></body></html>"""


def page(body_tpl: str, tab: str, refresh: bool = False, **ctx):
    body = render_template_string(body_tpl, **ctx)
    return render_template_string(BASE, body=body, tab=tab, refresh=refresh, job=JOB,
                                  msg=request.args.get("msg"), err=request.args.get("err"))


PICKS_TPL = """
{% if picks is none %}
<div class="card"><b>No picks yet.</b><p class="mute">Tap below to download the latest data and predict this week's
matches. The first time takes 1 to 2 minutes.</p>
<form method="post" action="/run/picks"><button>Get this week's picks</button></form></div>
{% else %}
<div class="row mute small" style="margin-bottom:8px"><span>Updated {{ updated }}</span>
<span>{{ n_value }} value pick{{'s' if n_value != 1}} · {{ picks|length }} matches</span></div>
{% if odds_note %}<div class="mute small" style="margin:-4px 0 8px">{{ odds_note }}</div>{% endif %}
<div class="card small mute">Fair odds = our price with no bookmaker margin. Only bet when <b>your</b> bookie pays
<b>more</b> than the fair odds. Tap a match to check your bookie's odds and log a paper bet.</div>
<div class="row" style="gap:6px;margin-bottom:10px">
<a class="btn {{'' if only_value else 'ghost'}}" style="margin:0" href="/?value=1">Value picks</a>
<a class="btn {{'ghost' if only_value else ''}}" style="margin:0" href="/">All matches</a></div>
{% for d, rows in groups %}<h2>{{ d }}</h2>
{% for r in rows %}<a href="/match?m={{ r.match|urlencode }}" style="color:inherit;text-decoration:none">
<div class="card">
<div class="row"><span class="mute small">{{ r.league }}</span>
{% if r.pick %}<span class="badge value">VALUE: {{ outcomes[r.pick] }} @ {{ '%.2f'|format(r.odds) }}</span>{% endif %}</div>
<div class="teams">{{ r.home }} <span class="mute">v</span> {{ r.away }}</div>
<div class="bar"><span style="width:{{ r['H%'] }}%"></span><span style="width:{{ r['D%'] }}%"></span><span style="width:{{ r['A%'] }}%"></span></div>
<div class="three small">
<div>Home {{ r['H%']|int }}%<b>{{ '%.2f'|format(r.fair_H) }}</b></div>
<div>Draw {{ r['D%']|int }}%<b>{{ '%.2f'|format(r.fair_D) }}</b></div>
<div>Away {{ r['A%']|int }}%<b>{{ '%.2f'|format(r.fair_A) }}</b></div></div>
{% if r.bk %}<div class="three small" style="margin-top:4px">{% for k in 'HDA' %}{% set b = r.bk.get(k) %}
<div style="background:none;padding:0" class="{{ 'pos' if b and b.value }}">{% if b %}{{ b.book }} <b style="display:inline;font-size:14px">{{ '%.2f'|format(b.price) }}</b>{% else %}–{% endif %}</div>{% endfor %}</div>
{% for v in r.bk_value %}<div style="margin-top:6px"><span class="badge value">VALUE at {{ v.book }}: {{ outcomes[v.k] }} @ {{ '%.2f'|format(v.price) }} ({{ '%+.0f'|format(v.edge*100) }}%)</span></div>{% endfor %}{% endif %}
{% if r.pick %}<div class="small mute" style="margin-top:6px">Edge {{ r.edge }}% at the best price we track.
Check your bookie pays at least {{ '%.2f'|format(r['fair_' ~ r.pick]) }}.</div>{% endif %}
</div></a>{% endfor %}{% endfor %}
{% if not groups %}<div class="card mute">No value picks right now. Tap "All matches" to see every fair price.</div>{% endif %}
{% endif %}"""


@app.route("/")
def home():
    p = load_picks()
    only_value = request.args.get("value") == "1"
    groups, n_value = [], 0
    store, min_edge = ko.load(), settings()["min_edge"]
    if p is not None:
        p["bk"] = [book_view(m, r, store, min_edge) for m, r in zip(p.match, p.to_dict("records"))]
        p["bk_value"] = [[v for v in b.values() if v["value"]] for b in p.bk]
        has_value = (p.pick != "") | p.bk_value.map(bool)
        n_value = int(has_value.sum())
        q = p[has_value] if only_value else p
        groups = [(d, g.to_dict("records")) for d, g in q.groupby("date", sort=False)]
    return page(PICKS_TPL, "picks", picks=p, groups=groups, n_value=n_value, only_value=only_value,
                updated=picks_updated(), outcomes=OUTCOMES, odds_note=odds_note(store))


def book_view(match: str, r: dict, store: dict, min_edge: float) -> dict:
    """Best automatic bookmaker price per outcome, with its edge over our fair odds."""
    out = {}
    for k, (book, price) in ko.best_prices(match, store).items():
        edge = price / r[f"fair_{k}"] - 1
        out[k] = {"k": k, "book": book, "price": price, "edge": edge,
                  "value": is_value(price, r[f"fair_{k}"], r[f"sharp_{k}"], min_edge)}
    return out


def odds_note(store: dict) -> str:
    h = ko.age_hours(store)
    if h is None:
        return ""
    when = f"{h*60:.0f} min" if h < 1 else f"{h:.0f} h" if h < 48 else f"{h/24:.0f} days"
    return f"Bookmaker odds from {when} ago" + (" (old: refresh on the Update tab)" if h > 12 else "")


MATCH_TPL = """
<a href="/" class="mute small" style="text-decoration:none">← All picks</a>
<div class="card" style="margin-top:8px"><div class="mute small">{{ r.league }} · {{ r.date }}</div>
<div class="teams">{{ r.home }} v {{ r.away }}</div>
<div class="small mute">Expected goals {{ r.xG }} · Over 2.5 goals {{ r['O2.5%']|int }}%</div></div>
{% if auto %}<div class="card"><div class="row"><b>Bookmaker odds</b><span class="small mute">{{ odds_note|replace('Bookmaker odds from ', 'updated ') }}</span></div>
<p class="small mute" style="margin:2px 0 6px">Green = pays more than our fair odds by {{ (min_edge*100)|round|int }}%+ and the sharp market agrees. Tap a price to log it as a paper bet.</p>
<table><tr><th></th>{% for k in 'HDA' %}<th class="r">{{ outcomes[k] }}</th>{% endfor %}</tr>
<tr><td class="mute">Fair</td>{% for k in 'HDA' %}<td class="r mute">{{ '%.2f'|format(r['fair_' ~ k]) }}</td>{% endfor %}</tr>
{% for book, o in auto.items() %}<tr><td>{{ book }}</td>{% for k in 'HDA' %}<td class="r">{% if o.get(k) %}{% set e = o[k] / r['fair_' ~ k] - 1 %}
<form method="post" action="/log" style="display:inline"><input type="hidden" name="m" value="{{ r.match }}">
<input type="hidden" name="pick" value="{{ k }}"><input type="hidden" name="odds" value="{{ o[k] }}"><input type="hidden" name="book" value="{{ book }}">
<button title="edge {{ '%+.1f'|format(e*100) }}%" class="{{ '' if is_value(o[k], r['fair_' ~ k], r['sharp_' ~ k], min_edge) else 'ghost' }}" style="display:inline-block;width:auto;margin:2px 0;padding:6px 9px;font-size:14px{{ ';color:#6b736e;border-color:#c9cfca' if e < 0 }}">{{ '%.2f'|format(o[k]) }}</button></form>
{% else %}<span class="mute">–</span>{% endif %}</td>{% endfor %}</tr>{% endfor %}</table></div>{% endif %}
{% if side_result %}<div class="card" id="side-result"><b>{{ outcomes[side_result.code] }}</b> @ {{ '%.2f'|format(side_result.odds) }}
<div class="small mute">Our chance {{ '%.0f'|format(100*side_result.p) }}% · fair {{ '%.2f'|format(1/side_result.p) }} · edge {{ '%+.1f'|format(side_result.edge*100) }}%</div>
{% if side_result.value %}<span class="badge value">VALUE</span>
{% elif side_result.edge < 0 %}<span class="badge bad">no value</span>
{% elif not side_result.sharp %}<span class="badge warn">above our number, but nothing to confirm it</span>
{% elif side_result.edge < min_edge %}<span class="badge warn">thin</span>
{% else %}<span class="badge warn">not confirmed by sharp market</span>{% endif %}
<form method="post" action="/log"><input type="hidden" name="m" value="{{ r.match }}"><input type="hidden" name="pick" value="{{ side_result.code }}">
<input type="hidden" name="odds" value="{{ side_result.odds }}"><input type="hidden" name="book" value="{{ book }}">
<button class="ghost">Log paper bet</button></form></div>{% endif %}
{% if r.extra %}<div class="card"><b>Goals and half time</b>
<table><tr><th>Most likely score</th><th class="r">Full time</th><th class="r">Half time</th></tr>
{% for i in range(3) %}<tr><td class="mute">{{ ['1st', '2nd', '3rd'][i] }}</td>
<td class="r"><b>{{ r.extra.scores[i][0] }}</b> <span class="mute">{{ '%.0f'|format(100*r.extra.scores[i][1]) }}%</span></td>
<td class="r"><b>{{ r.extra.half[i][0] }}</b> <span class="mute">{{ '%.0f'|format(100*r.extra.half[i][1]) }}%</span></td></tr>{% endfor %}</table>
<p class="small mute" style="margin:6px 0 0">Exact scores are hard: even the likeliest full-time score is right only about 1 time in 8.</p></div>
<div class="card"><b>Other bet types</b>
<p class="small mute" style="margin:2px 0 6px">Our chance and the fair odds for each. Check a price below before logging a paper bet.</p>
{% for g, codes in groups.items() if g != 'Result (3 way)' %}<details {{ 'open' if loop.index <= 3 }}><summary style="padding:12px 0;cursor:pointer"><b>{{ g }}</b></summary><table>
{% for c, name in codes.items() if c in r.extra.sel %}<tr><td>{{ name }}</td><td class="r">{{ '%.0f'|format(100*r.extra.sel[c][0]) }}%</td>
<td class="r"><b>{{ '%.2f'|format(1/r.extra.sel[c][0]) }}</b></td></tr>{% endfor %}</table></details>{% endfor %}
<form method="get" action="/match"><input type="hidden" name="m" value="{{ r.match }}">
<label for="bet">Bet</label><select id="bet" name="bet">{% for g, codes in groups.items() if g != 'Result (3 way)' %}<optgroup label="{{ g }}">
{% for c, name in codes.items() if c in r.extra.sel %}<option value="{{ c }}" {{ 'selected' if side_result and side_result.code == c }}>{{ name }}</option>{% endfor %}</optgroup>{% endfor %}</select>
<label for="price">Odds you see</label><input id="price" name="price" inputmode="decimal" required>
<label for="sbook">Bookmaker</label><select id="sbook" name="book">{% for b in books %}<option {{'selected' if b==book}}>{{ b }}</option>{% endfor %}</select>
<button>Check this bet</button></form>
<p class="small mute">Only double chance, draw no bet and over / under 2.5 goals have a sharp price to check against. The rest are never marked as value.</p></div>
{% else %}<div class="card small mute">Goals, half time and other bet types appear after the next "Update picks".</div>{% endif %}
<form method="get" action="/match"><input type="hidden" name="m" value="{{ r.match }}">
<div class="card"><b>{{ 'Other bookmaker' if auto else "Your bookie's odds" }}</b>
<p class="small mute" style="margin:2px 0 6px">For a bookmaker not listed above, type the 1X2 odds you see. Leave blank any you don't have.</p>
<label>Bookmaker</label><select name="book">{% for b in books %}<option {{'selected' if b==book}}>{{ b }}</option>{% endfor %}</select>
<div class="three" style="margin-top:6px">
{% for k in 'HDA' %}<div style="background:none;padding:0"><label>{{ outcomes[k] }}</label>
<input name="{{ k }}" inputmode="decimal" placeholder="fair {{ '%.2f'|format(r['fair_' ~ k]) }}" value="{{ odds[k] or '' }}"></div>{% endfor %}
</div><button>Check value</button></div></form>
{% if checked %}<div class="card"><b>Result</b>
{% for k in 'HDA' %}{% if odds[k] %}
<div class="row" style="padding:10px 0;border-bottom:1px solid var(--line)">
<div><b>{{ outcomes[k] }}</b> @ {{ '%.2f'|format(odds[k]) }}<br>
<span class="small mute">fair {{ '%.2f'|format(r['fair_' ~ k]) }} · edge {{ '%+.1f'|format(edge[k]*100) }}%</span></div>
<div style="text-align:right">
{% if value[k] %}<span class="badge value">VALUE</span>{% elif edge[k] >= min_edge %}<span class="badge warn">not confirmed by sharp market</span>{% elif edge[k] >= 0 %}<span class="badge warn">thin</span>
{% else %}<span class="badge bad">no value</span>{% endif %}
<form method="post" action="/log"><input type="hidden" name="m" value="{{ r.match }}">
<input type="hidden" name="pick" value="{{ k }}"><input type="hidden" name="odds" value="{{ odds[k] }}">
<input type="hidden" name="book" value="{{ book }}">
<button class="{{'' if value[k] else 'ghost'}}" style="padding:8px 12px;font-size:14px;width:auto">Log paper bet</button></form>
</div></div>{% endif %}{% endfor %}
<p class="small mute">Value means your odds beat our fair odds by at least {{ (min_edge*100)|round|int }}%
and also beat the sharp market's own fair odds.
Paper bets cost nothing: they record the odds you <i>could</i> get, so we can measure whether you beat the closing price.</p>
</div>{% endif %}"""


@app.route("/match")
def match():
    p = load_picks()
    m = request.args.get("m", "")
    if p is None or (p.match == m).sum() == 0:
        return redirect(url_for("home", msg="Match not found. Update picks first.", err=1))
    r = p[p.match == m].iloc[0].to_dict()
    s = settings()
    book = request.args.get("book") or s["book"]
    odds = {k: (num(request.args.get(k)) if request.args.get(k) else None) for k in "HDA"}
    odds = {k: (v if v and v > 1 else None) for k, v in odds.items()}
    edge = {k: (odds[k] / r[f"fair_{k}"] - 1 if odds[k] else None) for k in "HDA"}
    value = {k: bool(odds[k]) and is_value(odds[k], r[f"fair_{k}"], r[f"sharp_{k}"], s["min_edge"]) for k in "HDA"}
    checked = any(odds.values())
    if checked and book != s["book"]:
        save_settings(book=book)
    store = ko.load()
    code, price, side = request.args.get("bet"), num(request.args.get("price")), None
    if r["extra"] and code in r["extra"]["sel"] and price > 1:
        ours, sharp = r["extra"]["sel"][code]
        side = {"code": code, "odds": price, "p": ours, "sharp": sharp, "edge": price * ours - 1,
                "value": is_value(price, 1 / ours, 1 / sharp if sharp else np.nan, s["min_edge"])}
    return page(MATCH_TPL, "picks", r=r, odds=odds, edge=edge, value=value, is_value=is_value, checked=checked, book=book, books=BOOKS,
                side_result=side, groups=GROUPS, outcomes=OUTCOMES, min_edge=s["min_edge"], auto=ko.for_match(m, store), odds_note=odds_note(store))


@app.post("/log")
def log_bet():
    p = load_picks()
    m = request.form.get("m", "")
    if p is None or (p.match == m).sum() == 0:
        return redirect(url_for("home", msg="Match not found.", err=1))
    r = p[p.match == m].iloc[0]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            tracker.add(r.home, r.away, request.form["pick"], num(request.form["odds"]),
                        book=request.form.get("book", ""), stake=1.0)
    except SystemExit as e:
        return redirect(f"/match?m={quote(m)}&msg={quote(str(e))}&err=1")
    msg = f"Logged {OUTCOMES[request.form['pick']]} @ {request.form['odds']} for {m}."
    return redirect(url_for("bets", msg=msg))


BETS_TPL = """
{% if s.logged == 0 %}<div class="card"><b>No paper bets yet.</b>
<p class="mute">Open a match on the Picks tab, type your bookie's odds and tap "Log paper bet".</p></div>
{% else %}
<div class="stats">
<div class="card"><span class="mute small">Bets</span><b>{{ s.settled }}</b><span class="small mute">settled · {{ s.open }} open</span></div>
<div class="card"><span class="mute small">Avg CLV</span>
<b class="{{ cls(s.avg_clv) }}">{{ pct(s.avg_clv) }}</b><span class="small mute">vs closing price</span></div>
<div class="card"><span class="mute small">Beat the close</span><b>{{ pct0(s.beat_close) }}</b><span class="small mute">of bets</span></div>
<div class="card"><span class="mute small">Profit (units)</span><b class="{{ cls(s.profit) }}">{{ units(s.profit) }}</b>
<span class="small mute">ROI {{ pct(s.roi) }}</span></div>
</div>
<div class="card small" style="margin-top:10px">{{ verdict|safe }}</div>
{% if not s.by_book.empty %}<h2>By bookmaker</h2><div class="card"><table>
<tr><th>Book</th><th class="r">Bets</th><th class="r">Profit</th><th class="r">CLV</th></tr>
{% for b in s.by_book.to_dict('records') %}<tr><td>{{ b.book }}</td><td class="r">{{ b.bets }}</td>
<td class="r {{ cls(b.profit) }}">{{ '%+.2f'|format(b.profit) }}</td><td class="r {{ cls(b.avg_clv) }}">{{ pct(b.avg_clv) }}</td></tr>{% endfor %}
</table></div>{% endif %}
<h2>All bets</h2>
{% for b in s.bets.to_dict('records') %}<div class="card">
<div class="row"><span class="mute small">{{ b.date }} · {{ b.book or 'no book' }}</span>
{% if b.status == 'open' %}<span class="badge warn">open</span>
{% elif b.won == 'refund' %}<span class="badge warn">refunded</span>
{% elif b.pnl > 0 %}<span class="badge value">won {{ '%+.2f'|format(b.pnl) }}</span>
{% else %}<span class="badge bad">lost {{ '%+.2f'|format(b.pnl) }}</span>{% endif %}</div>
<div><b>{{ b.home }} v {{ b.away }}</b>{% if b.score == b.score and b.score %} <span class="mute">({{ b.score }})</span>{% endif %}</div>
<div class="small mute">{{ outcomes.get(b.pick, b.pick) }} @ {{ '%.2f'|format(b.odds) }} · our fair {{ '%.2f'|format(b.model_fair_odds) }}
{% if b.clv == b.clv %} · close fair {{ '%.2f'|format(b.close_fair_odds) }} · CLV <span class="{{ cls(b.clv) }}">{{ pct(b.clv) }}</span>{% endif %}</div>
{% if needs_first(b) %}<form method="post" action="/first"><input type="hidden" name="home" value="{{ b.home }}"><input type="hidden" name="away" value="{{ b.away }}">
<input type="hidden" name="date" value="{{ b.date }}"><p class="small" style="margin:8px 0 0">The result doesn't show who scored first. Which team was it?</p>
<div class="row" style="gap:6px"><button class="ghost" name="team" value="1">{{ b.home }}</button><button class="ghost" name="team" value="2">{{ b.away }}</button></div></form>{% endif %}
</div>{% endfor %}
{% endif %}
<form method="post" action="/run/settle"><button class="ghost">Settle finished games</button></form>
<p class="small mute">Settling downloads results and closing odds. football-data.co.uk usually adds weekend
results by Monday or Tuesday.</p>"""


def _pct(x, d=1):
    return "–" if x is None or not np.isfinite(x) else f"{x*100:+.{d}f}%"


@app.route("/bets")
def bets():
    s = tracker.summary()
    n = s["settled"]
    if n == 0:
        verdict = "Results appear here once games are settled."
    else:
        lo, hi = s.get("clv_lo", np.nan), s.get("clv_hi", np.nan)
        rng = f" (95% range {_pct(lo)} to {_pct(hi)})" if np.isfinite(lo) else ""
        if n < 100:
            verdict = (f"<b>Too early to judge</b>: {n} settled bet{'s' if n != 1 else ''}. Keep paper trading to at "
                       f"least 100. Average CLV so far {_pct(s['avg_clv'])}{rng}.")
        elif np.isfinite(lo) and lo > 0:
            verdict = f"<b class='pos'>Promising</b>: after {n} bets your CLV range{rng} is above zero."
        elif np.isfinite(hi) and hi < 0:
            verdict = f"<b class='neg'>No edge</b>: after {n} bets your CLV range{rng} is below zero. Do not bet real money."
        else:
            verdict = f"<b>Not proven yet</b>: after {n} bets the CLV range{rng} still includes zero. Keep going."
    return page(BETS_TPL, "bets", s=s, verdict=verdict, outcomes=OUTCOMES, pct=_pct, needs_first=tracker.needs_first,
                units=lambda x: "–" if x is None or not np.isfinite(x) else f"{x:+.2f}",
                pct0=lambda x: "–" if x is None or not np.isfinite(x) else f"{x*100:.0f}%",
                cls=lambda x: "" if x is None or not np.isfinite(x) else ("pos" if x > 0 else "neg" if x < 0 else ""))


@app.post("/first")
def first_goal():
    f = request.form
    try:
        n = tracker.set_first(f.get("home", ""), f.get("away", ""), f.get("date", ""), f.get("team", ""))
    except SystemExit as e:
        return redirect(url_for("bets", msg=str(e), err=1))
    return redirect(url_for("bets", msg=f"Settled {n} bet{'s' if n != 1 else ''}."))


UPDATE_TPL = """
{% if job.name %}<div class="card"><div class="row"><b>{{ job.name }}</b>
{% if job.running %}<span class="badge warn">working…</span>{% elif job.ok %}<span class="badge value">done {{ job.finished }}</span>
{% else %}<span class="badge bad">failed {{ job.finished }}</span>{% endif %}</div>
<pre>{{ job.log[-6000:] or 'Starting…' }}</pre>
{% if not job.running and job.ok %}<a class="btn" href="{{ '/bets' if job.name.startswith('Settle') else '/' }}">See results</a>{% endif %}
</div>{% endif %}
<div class="card"><b>Before each round</b><p class="small mute" style="margin:2px 0">Downloads results and odds, then predicts the upcoming matches.</p>
<form method="post" action="/run/picks"><button {{'disabled' if job.running}}>Update picks</button></form></div>
<div class="card"><b>After the games</b><p class="small mute" style="margin:2px 0">Fills in scores and closing odds for your open paper bets.</p>
<form method="post" action="/run/settle"><button {{'disabled' if job.running}}>Settle finished games</button></form></div>
<div class="card"><b>Bookmaker odds</b><p class="small mute" style="margin:2px 0">Fetches 1X2 odds from
{{ s.auto_books|join(', ') }} for this week's matches. Also runs after <i>Update picks</i>.
{% if s.oddspapi_key %}Free requests used this month: {{ used }} of {{ cap }} (about {{ per }} per fetch).{% else %}
<b>Needs a free OddsPapi key</b>: see Settings below.{% endif %}</p>
{% if odds_errors %}<p class="small neg" style="margin:4px 0">Last fetch problems: {% for b, e in odds_errors.items() %}{{ b }}: {{ e }}. {% endfor %}</p>{% endif %}
<form method="post" action="/run/odds"><button class="ghost" {{'disabled' if job.running or not s.oddspapi_key}}>Get bookmaker odds now</button></form></div>
<div class="card"><b>Every few weeks</b><p class="small mute" style="margin:2px 0">Retrains the blend on all finished matches (about a minute).</p>
<form method="post" action="/run/retrain"><button class="ghost" {{'disabled' if job.running}}>Retrain model</button></form></div>
<form method="post" action="/settings"><div class="card"><b>Settings</b>
<label>Bankroll (for suggested stakes)</label><input name="bankroll" inputmode="decimal" value="{{ '%g'|format(s.bankroll) }}">
<label>Minimum edge to call it value (%)</label><input name="min_edge" inputmode="decimal" value="{{ '%g'|format(s.min_edge*100) }}">
<label>Usual bookmaker</label><select name="book">{% for b in books %}<option {{'selected' if b==s.book}}>{{ b }}</option>{% endfor %}</select>
<label>OddsPapi key (for automatic odds)</label><input name="oddspapi_key" autocomplete="off" value="{{ s.oddspapi_key }}"
placeholder="paste your key here">
<p class="small mute" style="margin:4px 0">Free: sign up at <a href="https://oddspapi.io" target="_blank" rel="noopener">oddspapi.io</a>,
copy the API key from your account page and paste it here. The free plan gives 250 requests a month; the app uses
about {{ per }} per fetch and never more than {{ cap }}.</p>
<label>Bookmakers to fetch (each costs 1 request per fetch)</label>
{% for b in auto_books %}<label style="display:flex;gap:8px;align-items:center;font-size:16px;color:var(--ink)">
<input type="checkbox" name="auto_books" value="{{ b }}" style="width:auto" {{'checked' if b in s.auto_books}}> {{ b }}</label>{% endfor %}
<p class="small mute" style="margin:4px 0">SportPesa and Odibets aren't offered by the odds service, so type their odds by hand.</p>
<button class="ghost">Save</button><p class="small mute">New settings apply the next time you update picks.</p></div></form>"""


@app.route("/update")
def update():
    s, store = settings(), ko.load()
    return page(UPDATE_TPL, "update", refresh=JOB.running, job=JOB, s=s, books=BOOKS, auto_books=list(ko.BOOKS),
                used=ko.requests_used(store), cap=ko.MONTHLY_CAP, per=1 + len(s.get("auto_books") or []),
                odds_errors={b: e for b, e in (store.get("errors") or {}).items() if b in ko.BOOKS})


@app.post("/run/<name>")
def run(name):
    if name not in JOBS:
        return redirect(url_for("update"))
    label, fn = JOBS[name]
    if not JOB.start(label, fn):
        return redirect(url_for("update", msg="Something is already running. Wait for it to finish.", err=1))
    return redirect(url_for("update"))


@app.post("/settings")
def save():
    bankroll = num(request.form.get("bankroll"), DEFAULTS["bankroll"])
    min_edge = num(request.form.get("min_edge"), DEFAULTS["min_edge"] * 100) / 100
    save_settings(bankroll=max(bankroll, 0.0), min_edge=min(max(min_edge, 0.0), 0.5),
                  book=request.form.get("book") or DEFAULTS["book"],
                  oddspapi_key=request.form.get("oddspapi_key", "").strip(),
                  auto_books=[b for b in request.form.getlist("auto_books") if b in ko.BOOKS])
    return redirect(url_for("update", msg="Settings saved."))


# ---------------------------------------------------------------- launch

def lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; this just picks the Wi-Fi interface
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def serve(port: int = 8000, phone: bool = False, open_browser: bool = True) -> None:
    host = "0.0.0.0" if phone else "127.0.0.1"
    print(f"\n  Dashboard on this computer:  http://localhost:{port}")
    ip = lan_ip() if phone else None
    if ip:
        print(f"  On your phone (same Wi-Fi):  http://{ip}:{port}")
    if phone:
        print("  Note: anyone on this Wi-Fi can open it too, including the Settings page with your API key.")
    print("  Leave this window open while you use it. Press Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    app.run(host=host, port=port, debug=False, threaded=True)

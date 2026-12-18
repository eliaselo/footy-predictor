"""Automatic 1X2 odds from Kenyan bookmakers, via the OddsPapi API (https://oddspapi.io).

Why an API and not the bookmakers' own sites: their sites have no public API and their terms forbid
scraping. OddsPapi licenses the prices and has a free plan (250 requests a month, no card).

Coverage: Betika, Mozzart, SportyBet (+ Betway, 22Bet, 1xBet). SportPesa is not covered by any API we
found and OddsPapi no longer lists Odibets (checked Dec 2026), so type those odds in by hand.

Budget: one refresh = 1 request for the fixture list + 1 per bookmaker (all five leagues in one call),
so 4 requests with the default three books. Refreshes inside REFRESH_HOURS reuse the saved copy, and we
stop at MONTHLY_CAP requests so the free plan never runs out mid-month.

Saved in bets/kenya_odds.json: {"fetched_at", "matches": {"Arsenal v Chelsea": {"Betika": {"H":..}}}, ...}
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .data import LEAGUES as DATA_LEAGUES

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "bets" / "kenya_odds.json"
API = "https://api.oddspapi.io/v4"
SOCCER = 10
MARKET_1X2, OUTCOMES_1X2 = "101", {"101": "H", "102": "D", "103": "A"}
MONTHLY_CAP = 240           # free plan is 250/month; keep a little spare
REFRESH_HOURS = 2           # reuse saved odds younger than this unless forced
FIXTURE_MINUTES = 10        # reuse the match list this long within one update
SHARP = "pinnacle"          # sharp book used for fair prices when football-data has no fixtures yet
PAUSE = 0.6                 # seconds between calls (API asks for >= 0.5 s)

# dashboard name -> OddsPapi slug
BOOKS = {"Betika": "betika", "Mozzart": "mozzartbet", "SportyBet": "sportybet",
         "Betway": "betway", "22Bet": "22bet", "1xBet": "1xbet"}
DEFAULT_BOOKS = ["Betika", "Mozzart", "SportyBet"]

# our league name -> (OddsPapi category slug, tournament slugs it may use); IDs are looked up once and saved
LEAGUES = {"Premier League": ("england", ["premier-league"]),
           "La Liga": ("spain", ["laliga", "la-liga"]),
           "Bundesliga": ("germany", ["bundesliga"]),
           "Serie A": ("italy", ["serie-a"]),
           "Ligue 1": ("france", ["ligue-1"])}
KNOWN_IDS = {"Premier League": 17, "La Liga": 8}   # from OddsPapi's docs, used if the lookup fails


class OddsError(Exception):
    pass


class NoGames(OddsError):
    """The service works but this bookmaker has no prices for the matches asked about."""


# ---------------------------------------------------------------- storage

def load() -> dict:
    if STORE.exists():
        try:
            return json.loads(STORE.read_text())
        except (OSError, ValueError):
            pass
    return {"matches": {}, "errors": {}, "usage": {}, "tournaments": {}}


def _save(d: dict) -> None:
    STORE.parent.mkdir(exist_ok=True)
    STORE.write_text(json.dumps(d, indent=1))


def requests_used(d: dict | None = None) -> int:
    d = d or load()
    u = d.get("usage", {})
    return u.get("requests", 0) if u.get("month") == datetime.now(timezone.utc).strftime("%Y-%m") else 0


def age_hours(d: dict | None = None) -> float | None:
    d = d or load()
    if not d.get("fetched_at"):
        return None
    t = datetime.fromisoformat(d["fetched_at"])
    return (datetime.now(timezone.utc) - t).total_seconds() / 3600


# ---------------------------------------------------------------- API client

class Client:
    def __init__(self, key: str, store: dict, session=None):
        self.key, self.store, self.http = key.strip(), store, session or requests.Session()
        self.last = 0.0

    def get(self, path: str, **params):
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        u = self.store.setdefault("usage", {})
        if u.get("month") != month:
            u.update(month=month, requests=0)
        if u["requests"] >= MONTHLY_CAP:
            raise OddsError(f"Monthly limit reached ({MONTHLY_CAP} requests). Odds refresh again on the 1st.")
        wait = PAUSE - (time.monotonic() - self.last)
        if wait > 0:
            time.sleep(wait)
        u["requests"] += 1
        try:
            r = self.http.get(f"{API}/{path}", params={**params, "apiKey": self.key}, timeout=30,
                              headers={"User-Agent": "footy-predictor/1.0"})
        except requests.RequestException as e:
            raise OddsError(f"Could not reach OddsPapi ({e.__class__.__name__}). Check your internet.") from e
        finally:
            self.last = time.monotonic()
        if r.status_code in (401, 403):
            raise OddsError("OddsPapi refused the API key. Check it on the Update tab.")
        if r.status_code == 429:
            raise OddsError("OddsPapi says the request limit is used up. Try again later.")
        if r.status_code == 404 and "FIXTURE_NOT_FOUND" in r.text:
            raise NoGames("no prices for these matches right now")
        if r.status_code >= 400:
            raise OddsError(f"OddsPapi error {r.status_code}: {r.text[:200]}")
        return r.json()


def _items(data) -> list[dict]:
    """The API returns a list, or a dict wrapping one ('data', 'fixtures'...), or a dict keyed by id."""
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        if "fixtureId" in data or "tournamentId" in data and "tournamentSlug" in data:
            return [data]
        for k in ("data", "fixtures", "events", "tournaments", "results"):
            if k in data:
                return _items(data[k])
        vals = list(data.values())
        if vals and all(isinstance(v, dict) for v in vals):
            return vals
    return []


def tournament_ids(client: Client) -> dict[str, int]:
    saved = client.store.get("tournaments") or {}
    checked = client.store.get("tournaments_checked")
    recent = checked and datetime.now(timezone.utc) - datetime.fromisoformat(checked) < timedelta(days=30)
    if saved and (len(saved) == len(LEAGUES) or recent):
        return saved
    ids, ok = dict(KNOWN_IDS), False
    try:
        for t in _items(client.get("tournaments", sportId=SOCCER, language="en")):
            for league, (cat, slugs) in LEAGUES.items():
                if (str(t.get("categorySlug", "")).lower() == cat
                        and str(t.get("tournamentSlug", "")).lower() in slugs and t.get("tournamentId") is not None):
                    ids[league] = int(t["tournamentId"])
        ok = True
    except OddsError:
        if not ids:
            raise
    client.store["tournaments"] = ids
    if ok:
        client.store["tournaments_checked"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return ids


def upcoming(client: Client, ids: dict[str, int]) -> list[dict]:
    """Our leagues' matches in the next 9 days. Kept for a few minutes so one update asks only once."""
    now = datetime.now(timezone.utc)
    saved = client.store.get("upcoming") or {}
    if saved.get("at") and now - datetime.fromisoformat(saved["at"]) < timedelta(minutes=FIXTURE_MINUTES):
        return saved["fixtures"]
    by_id = {str(v): k for k, v in ids.items()}
    keep = ("fixtureId", "tournamentId", "startTime", "participant1Name", "participant2Name")
    fixtures = [{**{k: f.get(k) for k in keep}, "_league": by_id[str(f.get("tournamentId"))]}
                for f in _items(client.get("fixtures", sportId=SOCCER, statusId=0, language="en",
                                           **{"from": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                              "to": (now + timedelta(days=9)).strftime("%Y-%m-%dT%H:%M:%SZ")}))
                if str(f.get("tournamentId")) in by_id and f.get("fixtureId")]
    client.store["upcoming"] = {"at": now.isoformat(timespec="seconds"), "fixtures": fixtures}
    return fixtures


def one_x_two(book_odds: dict) -> dict[str, float] | None:
    """{'H': 2.1, 'D': 3.4, 'A': 3.5} from one bookmaker's entry, or None if not priced/suspended."""
    if not book_odds or book_odds.get("bookmakerIsActive") is False or book_odds.get("suspended"):
        return None
    m = (book_odds.get("markets") or {}).get(MARKET_1X2)
    if not m or m.get("marketActive") is False:
        return None
    out = {}
    for oid, k in OUTCOMES_1X2.items():
        players = ((m.get("outcomes") or {}).get(oid) or {}).get("players") or {}
        p = players.get("0") or (next(iter(players.values())) if players else None)
        if p and p.get("active", True) and isinstance(p.get("price"), (int, float)) and p["price"] > 1:
            out[k] = float(p["price"])
    return out or None


# ---------------------------------------------------------------- team-name matching

ALIASES = {
    "man united": "manchester united", "man utd": "manchester united", "man city": "manchester city",
    "nott'm forest": "nottingham forest", "nottm forest": "nottingham forest", "wolves": "wolverhampton",
    "spurs": "tottenham", "sheffield weds": "sheffield wednesday", "sheffield utd": "sheffield united",
    "ath madrid": "atletico madrid", "ath bilbao": "athletic bilbao", "betis": "real betis",
    "sociedad": "real sociedad", "celta": "celta vigo", "espanol": "espanyol", "vallecano": "rayo vallecano",
    "la coruna": "deportivo la coruna", "sp gijon": "sporting gijon", "m'gladbach": "monchengladbach",
    "ein frankfurt": "eintracht frankfurt", "fc koln": "koln", "1. fc cologne": "koln", "bayern munich": "bayern munchen",
    "paris sg": "paris saint germain", "st etienne": "saint etienne", "inter": "inter milan",
    "milan": "ac milan", "verona": "hellas verona", "west brom": "west bromwich", "qpr": "queens park rangers",
}
NOISE = {"fc", "afc", "cf", "sc", "ac", "as", "ssc", "sv", "vfb", "vfl", "tsg", "rc", "ogc", "cd", "ud", "sd",
         "rcd", "club", "calcio", "1899", "1846", "1848", "1909", "1910", "04", "05", "de", "the", "and"}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().strip()
    s = ALIASES.get(s, s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s.replace("&", " and "))
    return " ".join(w for w in s.split() if w not in NOISE)


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ta, tb = set(a.split()), set(b.split())
    contained = 0.9 if (ta <= tb or tb <= ta) else 0.0
    return max(contained, SequenceMatcher(None, a, b).ratio())


def match_fixtures(picks: list[dict], fixtures: list[dict]) -> dict[str, str]:
    """Map our 'Home v Away' to OddsPapi fixtureId, same league only, best name match."""
    out, taken = {}, set()
    for p in picks:
        best, best_s = None, 0.0
        for f in fixtures:
            if f.get("_league") != p["league"] or f["fixtureId"] in taken:
                continue
            sh, sa = similarity(p["home"], f.get("participant1Name", "")), similarity(p["away"], f.get("participant2Name", ""))
            if min(sh, sa) >= 0.5 and sh + sa > best_s:
                best, best_s = f, sh + sa
        if best is not None and best_s >= 1.3:
            out[p["match"]] = best["fixtureId"]
            taken.add(best["fixtureId"])
    return out


def map_teams(feed_names: set[str], our_names: set[str]) -> dict[str, str]:
    """OddsPapi team name -> football-data name, one to one, most similar pairs first."""
    pairs = sorted(((similarity(o, f), f, o) for f in feed_names for o in our_names), reverse=True)
    out, used = {}, set()
    for score, f, o in pairs:
        if score < 0.6:
            break
        if f not in out and o not in used:
            out[f] = o
            used.add(o)
    return out


def league_fixtures(key: str, teams: dict[str, set[str]], session=None, log=print) -> pd.DataFrame:
    """Upcoming league matches with sharp (Pinnacle) prices, shaped like data.load_fixtures().

    Used when football-data.co.uk hasn't published the next round yet. teams: league code -> this
    season's team names there. Matches without a sharp price or a known team are left out: the model
    alone is clearly worse than the market, so a fair price without the market would show false value.
    """
    store = load()
    client = Client(key, store, session)
    codes = {name: code for code, name in DATA_LEAGUES.items()}
    try:
        ids = tournament_ids(client)
        fixtures = upcoming(client, ids)
        if not fixtures:
            return pd.DataFrame()
        sharp = {}
        for f in _items(client.get("odds-by-tournaments", bookmaker=SHARP, language="en",
                                   tournamentIds=",".join(sorted({str(f["tournamentId"]) for f in fixtures})))):
            o = one_x_two((f.get("bookmakerOdds") or {}).get(SHARP))
            if o and len(o) == 3:
                sharp[str(f.get("fixtureId"))] = o
    finally:
        _save(store)
    rows, skipped = [], []
    for league in sorted({f["_league"] for f in fixtures}):
        group = [f for f in fixtures if f["_league"] == league]
        names = {n for f in group for n in (f["participant1Name"], f["participant2Name"]) if n}
        known = map_teams(names, teams.get(codes[league], set()))
        for f in group:
            home, away = known.get(f["participant1Name"]), known.get(f["participant2Name"])
            o = sharp.get(str(f["fixtureId"]))
            if not (home and away and o):
                skipped.append(f"{f['participant1Name']} v {f['participant2Name']}")
                continue
            start = pd.Timestamp(f["startTime"]).tz_convert("Europe/London")   # football-data uses UK dates
            rows.append({"league": codes[league], "date": start.tz_localize(None).normalize(), "home": home,
                         "away": away, **{f"open_{k}": o[k] for k in "HDA"},
                         **{f"{c}_{k}": np.nan for c in ("close", "b365", "max") for k in "HDA"}})
    log(f"Found {len(rows)} upcoming league matches on OddsPapi.")
    if skipped:
        log(f"Left out {len(skipped)} without a sharp price or a known team: {', '.join(skipped)}.")
    return pd.DataFrame(rows).sort_values(["date", "league", "home"], ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------- refresh

def refresh(key: str, picks: list[dict], books: list[str] | None = None, force: bool = False,
            session=None, log=print) -> dict:
    """Fetch odds for every pick from each Kenyan book. picks: dicts with match, home, away, league.

    Never raises for a single book failing: errors go in result['errors'] and other books still load.
    """
    store = load()
    books = [b for b in (DEFAULT_BOOKS if books is None else books) if b in BOOKS]
    if not books:
        raise OddsError("No bookmakers ticked. Choose some in Settings on the Update tab.")
    if not key:
        raise OddsError("No OddsPapi key yet. Get a free one at oddspapi.io and paste it on the Update tab.")
    age = age_hours(store)
    if not force and age is not None and age < REFRESH_HOURS and set(store.get("books", [])) >= set(books):
        log(f"Kenyan odds are {age*60:.0f} minutes old; reusing them to save your free requests.")
        return store
    client = Client(key, store, session)
    try:
        ids = tournament_ids(client)
        wanted = {lg: ids[lg] for lg in {p["league"] for p in picks} if lg in ids}
        if not wanted:
            raise OddsError("None of this week's leagues could be found on OddsPapi.")
        now = datetime.now(timezone.utc)
        fixtures = [f for f in upcoming(client, ids) if f["_league"] in wanted]
        link = match_fixtures(picks, fixtures)
        log(f"Found {len(link)} of {len(picks)} matches on OddsPapi.")
        by_fixture: dict[str, dict] = {}
        errors = {}
        for book in books:
            try:
                data = client.get("odds-by-tournaments", bookmaker=BOOKS[book], language="en",
                                  tournamentIds=",".join(str(v) for v in sorted(set(wanted.values()))))
                n = 0
                for f in _items(data):
                    bo = (f.get("bookmakerOdds") or {})
                    o = one_x_two(bo.get(BOOKS[book]) or (next(iter(bo.values())) if len(bo) == 1 else None))
                    if o and f.get("fixtureId"):
                        by_fixture.setdefault(str(f["fixtureId"]), {})[book] = o
                        n += 1
                log(f"  {book}: {n} matches priced")
            except NoGames as e:   # normal, not a fault: say so in the log only
                log(f"  {book}: {e}")
            except OddsError as e:
                errors[book] = str(e)
                log(f"  {book}: failed ({e})")
                if "Monthly limit" in str(e) or "API key" in str(e):
                    break
        matches = {m: by_fixture[str(fid)] for m, fid in link.items() if str(fid) in by_fixture}
        if not matches and errors:
            raise OddsError("; ".join(f"{b}: {e}" for b, e in errors.items()))
        store.update(fetched_at=now.isoformat(timespec="seconds"), matches=matches, errors=errors, books=books)
        log(f"Saved Kenyan odds for {len(matches)} matches. Requests used this month: {requests_used(store)}"
            f"/{MONTHLY_CAP}.")
        return store
    finally:
        _save(store)   # always keep the request counter, even after an error


def for_match(match: str, store: dict | None = None) -> dict[str, dict[str, float]]:
    return (store or load()).get("matches", {}).get(match, {})


def best_prices(match: str, store: dict | None = None) -> dict[str, tuple[str, float]]:
    """{'H': ('Betika', 2.15), ...}: best Kenyan price per outcome."""
    best = {}
    for book, o in for_match(match, store).items():
        for k, v in o.items():
            if k not in best or v > best[k][1]:
                best[k] = (book, v)
    return best

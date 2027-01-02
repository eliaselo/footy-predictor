"""Download and normalise football-data.co.uk CSVs."""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
LEAGUES = {"E0": "Premier League", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}
# Second divisions: never predicted, only used to rate promoted teams on real matches.
FEEDERS = {"E0": "E1", "SP1": "SP2", "D1": "D2", "I1": "I2", "F1": "F2"}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def season_codes(first: int = 2017, last: int | None = None) -> list[str]:
    """Season codes like '1718' from a start year to the current season."""
    if last is None:
        today = pd.Timestamp.today()
        last = today.year if today.month >= 7 else today.year - 1
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(first, last + 1)]


def _get(url: str) -> bytes:
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": "footy-model/0.1"})
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def download(leagues=None, seasons=None, refresh_current: bool = True) -> None:
    """Download season CSVs into data/raw. Past seasons are cached; the current one is refreshed."""
    leagues = leagues or [*LEAGUES, *FEEDERS.values()]
    seasons = seasons or season_codes()
    raw = DATA_DIR / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for s in seasons:
        for lg in leagues:
            path = raw / f"{lg}_{s}.csv"
            if path.exists() and path.stat().st_size > 0 and not (refresh_current and s == seasons[-1]):
                continue
            try:
                path.write_bytes(_get(BASE.format(season=s, league=lg)))
                print(f"downloaded {lg} {s}")
            except Exception as e:  # noqa: BLE001
                print(f"skip {lg} {s}: {e}")
    (DATA_DIR / "fixtures.csv").write_bytes(_get(FIXTURES_URL))
    print("downloaded upcoming fixtures")


def _first(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Row-wise first non-null value across candidate columns."""
    out = pd.Series(np.nan, index=df.index)
    for c in cols:
        if c in df.columns:
            out = out.fillna(pd.to_numeric(df[c], errors="coerce"))
    return out


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw columns to a fixed schema.

    Odds kept per outcome k in (H, D, A):
      open_k  : sharp price available when the CSV snapshot was taken (Pinnacle, else Betfair exchange, else average)
      close_k : sharp closing price (Pinnacle close, else Betfair exchange close, else average close)
      b365_k  : Bet365 pre-match price (a realistic soft-book price to bet at)
      max_k   : best price across books at snapshot (optimistic, line-shopping upper bound)
    open_ and close_ also exist for O and U: over and under 2.5 goals. hthg/htag are the half-time goals, hc/ac the corners.
    """
    df = df.copy()
    df.columns = [c.replace("﻿", "") for c in df.columns]
    out = pd.DataFrame({
        "league": df["Div"],
        "date": pd.to_datetime(df["Date"], dayfirst=True, format="mixed"),
        "home": df["HomeTeam"].str.strip(),
        "away": df["AwayTeam"].str.strip(),
    })
    if "FTHG" in df.columns:
        out["hg"] = pd.to_numeric(df["FTHG"], errors="coerce")
        out["ag"] = pd.to_numeric(df["FTAG"], errors="coerce")
        for src, dst in (("HS", "hs"), ("AS", "as_"), ("HST", "hst"), ("AST", "ast")):
            out[dst] = pd.to_numeric(df[src], errors="coerce") if src in df.columns else np.nan
        for src, dst in (("HTHG", "hthg"), ("HTAG", "htag"), ("HC", "hc"), ("AC", "ac")):
            out[dst] = pd.to_numeric(df[src], errors="coerce") if src in df.columns else np.nan
    for k in "HDA":
        out[f"open_{k}"] = _first(df, [f"PS{k}", f"BFE{k}", f"Avg{k}", f"BbAv{k}"])
        out[f"close_{k}"] = _first(df, [f"PSC{k}", f"BFEC{k}", f"AvgC{k}", f"PS{k}", f"BFE{k}", f"Avg{k}"])
        out[f"b365_{k}"] = _first(df, [f"B365{k}"])
        out[f"max_{k}"] = _first(df, [f"Max{k}", f"BbMx{k}", f"B365{k}"])
    for sign, k in ((">", "O"), ("<", "U")):
        out[f"open_{k}"] = _first(df, [f"P{sign}2.5", f"BFE{sign}2.5", f"Avg{sign}2.5", f"BbAv{sign}2.5"])
        out[f"close_{k}"] = _first(df, [f"PC{sign}2.5", f"BFEC{sign}2.5", f"AvgC{sign}2.5"])
    return out


def load_results(leagues=None) -> pd.DataFrame:
    leagues = leagues or list(LEAGUES)
    frames = []
    for path in sorted((DATA_DIR / "raw").glob("*.csv")):
        lg, season = path.stem.split("_")
        if lg not in leagues or path.stat().st_size == 0:
            continue
        raw = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")
        raw = raw.dropna(subset=["HomeTeam", "AwayTeam"])
        d = normalise(raw)
        d["season"] = season
        frames.append(d)
    df = pd.concat(frames, ignore_index=True).dropna(subset=["hg", "ag"])
    df["hg"] = df["hg"].astype(int)
    df["ag"] = df["ag"].astype(int)
    df["result"] = np.select([df.hg > df.ag, df.hg == df.ag], [0, 1], 2)  # 0=H,1=D,2=A
    return df.sort_values(["date", "league", "home"]).reset_index(drop=True)


def load_feeders() -> pd.DataFrame | None:
    """Second-division results, or None if they haven't been downloaded yet."""
    codes = list(FEEDERS.values())
    if not any((DATA_DIR / "raw").glob(f"{c}_*.csv") for c in codes):
        return None
    return load_results(codes)


def load_fixtures(leagues=None) -> pd.DataFrame:
    leagues = leagues or list(LEAGUES)
    raw = pd.read_csv(DATA_DIR / "fixtures.csv", encoding="utf-8-sig", encoding_errors="replace")
    raw = raw[raw["Div"].isin(leagues)].dropna(subset=["HomeTeam", "AwayTeam"])
    return normalise(raw).reset_index(drop=True)

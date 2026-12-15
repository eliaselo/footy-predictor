import json

import pytest

from footy import kenya_odds as ko
from footy import tracker, web
from tests.test_web import _setup


def _price(h, d, a, active=True):
    pl = lambda p: {"players": {"0": {"active": True, "price": p, "bookmakerOutcomeId": "x"}}}
    return {"bookmakerIsActive": active, "suspended": False,
            "markets": {"101": {"marketActive": True, "outcomes": {"101": pl(h), "102": pl(d), "103": pl(a)}},
                        "104": {"marketActive": True, "outcomes": {}}}}


class FakeResp:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.text = data, status, json.dumps(data)

    def json(self):
        return self.data


class FakeSession:
    def __init__(self, fail_book=None):
        self.calls, self.fail_book = [], fail_book

    def get(self, url, params=None, timeout=None, headers=None):
        path = url.rsplit("/", 1)[-1]
        self.calls.append((path, dict(params)))
        assert params["apiKey"] == "KEY"
        if path == "tournaments":
            return FakeResp([{"tournamentId": 17, "tournamentSlug": "premier-league", "categorySlug": "england"},
                             {"tournamentId": 99, "tournamentSlug": "premier-league", "categorySlug": "wales"}])
        if path == "fixtures":
            return FakeResp([
                {"fixtureId": "id1", "tournamentId": 17, "participant1Name": "Arsenal FC",
                 "participant2Name": "Chelsea FC"},
                {"fixtureId": "id2", "tournamentId": 17, "participant1Name": "Manchester United",
                 "participant2Name": "Nottingham Forest"},
                {"fixtureId": "id3", "tournamentId": 99, "participant1Name": "Arsenal", "participant2Name": "Chelsea"}])
        if path == "odds-by-tournaments":
            slug = params["bookmaker"]
            if slug == self.fail_book:
                return FakeResp({"error": "boom"}, 500)
            if slug == "betika":   # list shape
                return FakeResp([{"fixtureId": "id1", "bookmakerOdds": {"betika": _price(2.15, 3.3, 3.9)}},
                                 {"fixtureId": "id2", "bookmakerOdds": {"betika": _price(1.8, 3.6, 4.4)}}])
            # dict-keyed shape, one suspended book entry
            return FakeResp({"id1": {"fixtureId": "id1", "bookmakerOdds": {slug: _price(2.05, 3.5, 3.7)}},
                             "id2": {"fixtureId": "id2", "bookmakerOdds": {slug: _price(1.9, 3.4, 4, active=False)}}})
        raise AssertionError(path)


PICKS = [{"match": "Arsenal v Chelsea", "home": "Arsenal", "away": "Chelsea", "league": "Premier League"},
         {"match": "Man United v Nott'm Forest", "home": "Man United", "away": "Nott'm Forest",
          "league": "Premier League"},
         {"match": "Bayern Munich v Dortmund", "home": "Bayern Munich", "away": "Dortmund", "league": "Bundesliga"}]


@pytest.fixture(autouse=True)
def _store(tmp_path, monkeypatch):
    monkeypatch.setattr(ko, "STORE", tmp_path / "kenya_odds.json")
    monkeypatch.setattr(ko, "PAUSE", 0)


def test_refresh_matches_names_and_parses_shapes():
    sess = FakeSession()
    out = ko.refresh("KEY", PICKS, ["Betika", "Mozzart"], session=sess, log=lambda *a: None)
    assert out["matches"]["Arsenal v Chelsea"] == {"Betika": {"H": 2.15, "D": 3.3, "A": 3.9},
                                                   "Mozzart": {"H": 2.05, "D": 3.5, "A": 3.7}}
    # inactive Mozzart entry dropped, Betika kept
    assert out["matches"]["Man United v Nott'm Forest"] == {"Betika": {"H": 1.8, "D": 3.6, "A": 4.4}}
    assert ko.best_prices("Arsenal v Chelsea") == {"H": ("Betika", 2.15), "D": ("Mozzart", 3.5),
                                                  "A": ("Betika", 3.9)}
    # 1 tournaments lookup + 1 fixtures + 2 books; Welsh league not confused with English
    assert [c[0] for c in sess.calls] == ["tournaments", "fixtures", "odds-by-tournaments", "odds-by-tournaments"]
    assert sess.calls[2][1]["tournamentIds"] == "17"
    assert ko.requests_used() == 4
    # second refresh within REFRESH_HOURS reuses the saved odds: no new requests
    ko.refresh("KEY", PICKS, ["Betika", "Mozzart"], session=sess, log=lambda *a: None)
    assert len(sess.calls) == 4
    # forced refresh skips the tournament lookup and the minutes-old match list (cached)
    ko.refresh("KEY", PICKS, ["Betika"], force=True, session=sess, log=lambda *a: None)
    assert [c[0] for c in sess.calls[4:]] == ["odds-by-tournaments"]


def test_one_book_failing_keeps_others():
    out = ko.refresh("KEY", PICKS, ["Betika", "Mozzart"], session=FakeSession(fail_book="mozzartbet"),
                     log=lambda *a: None)
    assert "Mozzart" in out["errors"] and out["matches"]["Arsenal v Chelsea"]["Betika"]["H"] == 2.15


def test_monthly_cap_and_missing_key(monkeypatch):
    with pytest.raises(ko.OddsError, match="No OddsPapi key"):
        ko.refresh("", PICKS, session=FakeSession())
    with pytest.raises(ko.OddsError, match="No bookmakers"):
        ko.refresh("KEY", PICKS, [], session=FakeSession())
    monkeypatch.setattr(ko, "MONTHLY_CAP", 2)
    with pytest.raises(ko.OddsError):
        ko.refresh("KEY", PICKS, ["Betika"], session=FakeSession(), log=lambda *a: None)
    assert ko.requests_used() == 2   # counter saved even though it failed


def test_bad_key_message():
    class Bad(FakeSession):
        def get(self, *a, **k):
            return FakeResp({}, 401)
    with pytest.raises(ko.OddsError, match="API key"):
        ko.refresh("KEY", PICKS, session=Bad(), log=lambda *a: None)


@pytest.mark.parametrize("a,b", [("Man United", "Manchester United"), ("Nott'm Forest", "Nottingham Forest FC"),
                                 ("Ath Madrid", "Atlético Madrid"), ("M'gladbach", "Borussia Mönchengladbach"),
                                 ("Paris SG", "Paris Saint-Germain"), ("FC Koln", "1. FC Cologne"), ("Inter", "Inter Milan")])
def test_name_similarity(a, b):
    assert ko.similarity(a, b) >= 0.75


def test_dashboard_shows_auto_odds_and_logs_in_one_tap(tmp_path, monkeypatch):
    c = _setup(tmp_path, monkeypatch)
    ko.refresh("KEY", PICKS[:1], ["Betika", "Mozzart"], session=FakeSession(), log=lambda *a: None)
    home = c.get("/").data
    assert b"VALUE at Betika: Home win @ 2.15" in home
    page = c.get("/match?m=Arsenal%20v%20Chelsea").data
    assert b"Bookmaker odds" in page and b"2.15" in page and b"Mozzart" in page
    r = c.post("/log", data={"m": "Arsenal v Chelsea", "pick": "H", "odds": "2.15", "book": "Betika"})
    assert r.status_code == 302
    assert (tracker._load().book == "Betika").all()
    upd = c.get("/update").data
    assert b"OddsPapi key" in upd and b"Get bookmaker odds now" in upd


class FeedSession(FakeSession):
    def get(self, url, params=None, timeout=None, headers=None):
        path = url.rsplit("/", 1)[-1]
        if path == "fixtures":
            self.calls.append((path, dict(params)))
            mk = lambda i, h, a, t="2026-12-19T23:30:00.000Z": {"fixtureId": i, "tournamentId": 17, "startTime": t,
                                                               "participant1Name": h, "participant2Name": a}
            return FakeResp([mk("id1", "Manchester City", "Arsenal FC"), mk("id2", "Manchester United", "Chelsea FC"),
                             mk("id3", "Unknown Rovers", "Everton FC"),
                             {"fixtureId": "cup", "tournamentId": 21, "participant1Name": "Arsenal FC"}])
        if path == "odds-by-tournaments" and params["bookmaker"] == "pinnacle":
            self.calls.append((path, dict(params)))
            return FakeResp([{"fixtureId": "id1", "bookmakerOdds": {"pinnacle": _price(1.9, 3.8, 4.1)}},
                             {"fixtureId": "id3", "bookmakerOdds": {"pinnacle": _price(1.9, 3.8, 4.1)}}])
        return super().get(url, params, timeout, headers)


def test_league_fixtures_use_our_names_and_need_a_sharp_price():
    sess, logs = FeedSession(), []
    teams = {"E0": {"Man City", "Man United", "Arsenal", "Chelsea", "Everton"}}
    fx = ko.league_fixtures("KEY", teams, session=sess, log=logs.append)
    # no sharp price (id2), unknown team (id3) and the cup game are all left out
    assert fx[["league", "home", "away"]].values.tolist() == [["E0", "Man City", "Arsenal"]]
    assert fx.loc[0, ["open_H", "open_D", "open_A"]].tolist() == [1.9, 3.8, 4.1]
    assert str(fx.date[0].date()) == "2026-12-19" and fx.max_H.isna().all()
    assert "Left out 2" in logs[-1]
    # the odds fetch straight after reuses the match list
    ko.refresh("KEY", PICKS[:1], ["Betika"], session=sess, log=lambda *a: None)
    assert [c[0] for c in sess.calls].count("fixtures") == 1


def test_map_teams_keeps_similar_names_apart():
    m = ko.map_teams({"Manchester City", "Manchester United", "Inter Milano", "AC Milan"},
                     {"Man City", "Man United", "Inter", "Milan"})
    assert m == {"Manchester City": "Man City", "Manchester United": "Man United", "Inter Milano": "Inter",
                 "AC Milan": "Milan"}


def test_book_without_games_is_not_an_error():
    class Empty(FakeSession):
        def get(self, url, params=None, timeout=None, headers=None):
            if (params or {}).get("bookmaker") == "mozzartbet":
                return FakeResp({"error": {"code": "FIXTURE_NOT_FOUND"}}, 404)
            return super().get(url, params, timeout, headers)
    logs = []
    out = ko.refresh("KEY", PICKS, ["Betika", "Mozzart"], session=Empty(), log=logs.append)
    assert out["errors"] == {} and "Betika" in out["matches"]["Arsenal v Chelsea"]
    assert any("Mozzart: no prices" in x for x in logs)


def test_saved_settings_drop_books_no_longer_offered(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "SETTINGS", tmp_path / "s.json")
    (tmp_path / "s.json").write_text('{"auto_books": ["Betika", "Odibets"]}')
    assert web.settings()["auto_books"] == ["Betika"]

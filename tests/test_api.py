# calls every API address and checks the answers make sense.
# needs a loaded database, gets skipped automatically if there isnt one
"""Integration tests for the API. They need a loaded database.

They connect to DATABASE_URL (default postgresql://nfl:nfl@localhost:5432/nfl) and are
skipped automatically when no database is reachable, so `pytest` still works offline.
Load at least the 2023 season first:  python ingest.py --seasons 2023
The prediction tests also need predictions for 2023, which take a few earlier
seasons of history:  python ingest.py --seasons 2020-2023 && python model.py
"""
import sys
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import api  # noqa: E402
import board  # noqa: E402


# is there a database with 2023 data to test against
def _db_available() -> bool:
    try:
        with psycopg.connect(api.DATABASE_URL, connect_timeout=2) as conn:
            return conn.execute("SELECT COUNT(*) FROM games WHERE season = 2023").fetchone()[0] > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _db_available(), reason="no loaded database at DATABASE_URL")
client = TestClient(api.app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_player_search_is_case_insensitive_and_limited():
    rows = client.get("/players", params={"q": "MAHOMES", "limit": 1}).json()
    assert len(rows) == 1
    assert rows[0]["display_name"] == "Patrick Mahomes"
    assert rows[0]["position"] == "QB"


def test_player_search_rejects_short_query():
    assert client.get("/players", params={"q": "m"}).status_code == 422


def test_player_seasons_returns_one_row_per_season():
    mahomes = client.get("/players", params={"q": "mahomes"}).json()[0]["player_id"]
    rows = client.get(f"/players/{mahomes}/seasons").json()
    seasons = [r["season"] for r in rows]
    assert seasons == sorted(set(seasons))
    assert 2023 in seasons
    assert all(r["games"] <= 17 for r in rows)      # regular season only


def test_unknown_player_is_404():
    assert client.get("/players/not-a-real-id/seasons").status_code == 404


def test_passing_leaders_sorted_and_filtered():
    rows = client.get("/leaders/passing", params={"season": 2023, "min_attempts": 300, "limit": 5}).json()
    assert len(rows) == 5
    epa = [r["epa_per_attempt"] for r in rows]
    assert epa == sorted(epa, reverse=True)
    assert all(r["attempts"] >= 300 for r in rows)


def test_team_seasons_counts_add_up():
    rows = client.get("/teams/kc/seasons").json()       # lowercase abbreviation works too
    row = next(r for r in rows if r["season"] == 2023)
    assert row["wins"] + row["losses"] + row["ties"] == 17
    assert row["wins"] == 11


def test_unknown_team_is_404():
    assert client.get("/teams/XYZ/seasons").status_code == 404


# ---- predictions and betting (python model.py has to have run) ----------
# has model.py been run so there are predictions to test
def _has_predictions() -> bool:
    try:
        with psycopg.connect(api.DATABASE_URL, connect_timeout=2) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM game_predictions JOIN games USING (game_id) WHERE season = 2023"
            ).fetchone()[0] > 0
    except Exception:
        return False


needs_predictions = pytest.mark.skipif(not _has_predictions(), reason="run model.py first")


@needs_predictions
def test_predictions_for_a_week_are_consistent():
    rows = client.get("/predictions", params={"season": 2023, "week": 1}).json()
    assert len(rows) == 16
    for r in rows:
        assert 0 < r["home_win_prob"] < 1
        assert r["proj_margin"] == pytest.approx(r["home_proj"] - r["away_proj"], abs=1e-3)
        assert r["proj_total"] == pytest.approx(r["home_proj"] + r["away_proj"], abs=1e-3)
        assert (r["home_win_prob"] > 0.5) == (r["proj_margin"] > 0)


@needs_predictions
def test_evaluate_bet_math_and_validation():
    game = client.get("/predictions", params={"season": 2023, "week": 1}).json()[0]["game_id"]
    res = client.get("/bets/evaluate", params={"game_id": game, "market": "spread", "side": "home",
                                               "odds": -110, "bankroll": 1000}).json()
    assert res["break_even_prob"] == pytest.approx(0.5238, abs=1e-3)
    assert 0 <= res["suggested_stake"] <= 30           # 3% cap of a 1000 bankroll
    bad = client.get("/bets/evaluate", params={"game_id": game, "market": "total", "side": "home", "odds": -110})
    assert bad.status_code == 422
    assert client.get("/bets/evaluate", params={"game_id": "nope", "market": "spread", "side": "home",
                                                "odds": -110}).status_code == 404


@needs_predictions
def test_backtest_endpoint_reports_model_and_market():
    body = client.get("/model/backtest").json()
    overall = next(r for r in body["accuracy"] if r["season"] == "all")
    assert overall["games"] > 0 and 0 < overall["model_brier"] < 0.25
    assert {r["market"] for r in body["betting"]} == {"spread", "total", "moneyline"}


@needs_predictions
def test_late_news_override_marks_a_player_out():
    import model

    with psycopg.connect(api.DATABASE_URL) as conn:
        _, _, _, base = model.load_inputs(conn)
        nxt = board.next_week(conn)
        if nxt is None:
            pytest.skip("no upcoming games")
        row = conn.execute("""
            SELECT s.team, p.display_name FROM player_game_stats s
            JOIN players p USING (player_id) JOIN games g USING (game_id)
            WHERE g.season = %s AND p.position = 'RB' ORDER BY g.gameday DESC, s.rushing_yards DESC NULLS LAST
            LIMIT 1""", (nxt[0],)).fetchone()
        _, _, _, after = model.load_inputs(conn, outs=[f"{row[0]}:{row[1]}"])

    def total(df):
        sel = (df.season == nxt[0]) & (df.week == nxt[1]) & (df.team == row[0])
        return df.loc[sel, "off_missing_prod"].sum()
    assert total(after) > total(base)

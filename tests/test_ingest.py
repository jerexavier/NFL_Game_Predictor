# checks that the loaders helper functions work.
# no database or internet needed. run with: pytest
"""Unit tests for the pure helper functions in ingest.py (no database or network needed).

These only test functions that take plain values in and return plain values out
(parse_seasons, to_rows, prepare). The download and database parts are not
tested here, which is deliberate: unit tests should run in under a second
anywhere, including on a laptop with no internet. tests/test_api.py covers the
database side.

Run with:  pytest
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

# makes import ingest work when you run pytest from the project folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest import normalize_name, parse_seasons, prepare, to_rows  # noqa: E402


def test_parse_single_season():
    assert parse_seasons("2026") == [2026]


def test_parse_range():
    assert parse_seasons("2024-2026") == [2024, 2025, 2026]


def test_parse_default_range():
    # the scripts default. nfl seasons go by the year they start, so
    # 2023-2026 is the 2023-24 season through the 2026-27 season (still going)
    assert parse_seasons("2023-2026") == [2023, 2024, 2025, 2026]


def test_parse_list_and_dedupe():
    assert parse_seasons("2026,2024,2024") == [2024, 2026]


def test_parse_bad_range():
    with pytest.raises(ValueError):
        parse_seasons("2026-2023")


def test_to_rows_turns_nan_into_none():
    df = pd.DataFrame({"a": [1, 2], "b": [1.5, float("nan")], "c": ["x", None]})
    rows = to_rows(df, ["a", "b", "c"])
    assert rows == [(1, 1.5, "x"), (2, None, None)]
    assert type(rows[0][0]) is int  # plain python ints not numpy, so the driver can handle them


def test_prepare_drops_rows_without_player_id_and_builds_players():
    # tiny made up frames with only the columns prepare() uses. the same
    # player shows up twice with different names so we can check that the latest name wins
    teams = pd.DataFrame({"team_abbr": ["KC"]})
    games = pd.DataFrame({"game_id": ["g1"], "overtime": [float("nan")]})
    stats = pd.DataFrame({
        "player_id": ["p1", "p1", None],
        "player_display_name": ["Old Name", "New Name", "Ghost"],
        "position": ["QB", "QB", "QB"],
        "season": [2025, 2026, 2026],
        "week": [1, 1, 1],
    })
    _, games_out, players, stats_out = prepare(teams, games, stats)

    assert len(stats_out) == 2                       # the row with no player_id is gone
    assert list(players["player_id"]) == ["p1"]
    assert players.loc[0, "display_name"] == "New Name"  # latest name wins
    assert bool(games_out.loc[0, "overtime"]) is False   # missing overtime flag turns into False


def test_prepare_keeps_unplayed_games():
    # the current season gets loaded mid year, so the schedule has games that
    # havent been played yet (no score, no overtime flag). they have to go through
    # prepare() untouched: the row goes in with NULL scores now, and the next
    # rerun of ingest.py fills in the real score once the game is played
    teams = pd.DataFrame({"team_abbr": ["KC"]})
    games = pd.DataFrame({
        "game_id": ["2026_01_KC_SEA", "2026_18_KC_SEA"],
        "overtime": [0, float("nan")],
        "home_score": [27, float("nan")],
    })
    stats = pd.DataFrame({
        "player_id": ["p1"], "player_display_name": ["Someone"],
        "position": ["QB"], "season": [2026], "week": [1],
    })
    _, games_out, _, _ = prepare(teams, games, stats)

    assert len(games_out) == 2                           # the unplayed game is still there
    assert pd.isna(games_out.loc[1, "home_score"])       # and its score is still missing (-> SQL NULL)
    assert bool(games_out.loc[1, "overtime"]) is False   # missing flag defaults to False, not NaN

def test_normalize_name_matches_across_sources():
    assert normalize_name("Marvin Harrison Jr.") == "marvin harrison"
    assert normalize_name("A.J. Brown") == "aj brown"
    assert normalize_name("Joe Milton III") == "joe milton"

# checks the scouts notebook (features.py).
# most important test: a games own result can never leak into its own prediction
"""Unit tests for features.py: above all, that no game's result leaks into its own features."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features import QB_PRIOR, build_features, elo_shift  # noqa: E402


# tiny fake 3 game schedule to test with
def make_games():
    """Three-game toy schedule: A hosts B twice, then B hosts A (unplayed)."""
    return pd.DataFrame({
        "game_id": ["g1", "g2", "g3"],
        "season": [2025, 2025, 2025],
        "week": [1, 2, 3],
        "gameday": pd.to_datetime(["2025-09-07", "2025-09-14", "2025-09-21"]),
        "home_team": ["A", "A", "B"],
        "away_team": ["B", "B", "A"],
        "home_score": [30, 20, float("nan")],
        "away_score": [10, 17, float("nan")],
        "location": ["Home", "Home", "Home"],
        "home_qb_id": ["qa", "qa", "qb"],
        "away_qb_id": ["qb", "qb", "qa"],
    })


OFFENSE = pd.DataFrame({"game_id": ["g1", "g1", "g2", "g2"], "team": ["A", "B", "A", "B"],
                        "off_epa": [10.0, -5.0, 3.0, 1.0], "plays": [60, 55, 62, 58]})
QB_GAMES = pd.DataFrame({"player_id": ["qa", "qb", "qa", "qb"], "game_id": ["g1", "g1", "g2", "g2"],
                         "passing_epa": [12.0, -6.0, 4.0, 2.0], "dropbacks": [35, 40, 33, 38]})


# grab one teams row for one game
def team_row(feats, game_id, team):
    return feats[(feats["game_id"] == game_id) & (feats["team"] == team)].iloc[0]


def test_two_rows_per_game_and_unplayed_games_kept():
    feats = build_features(make_games(), OFFENSE, QB_GAMES)
    assert len(feats) == 6
    assert feats[feats["game_id"] == "g3"]["points_for"].isna().all()


def test_first_game_uses_priors_only():
    feats = build_features(make_games(), OFFENSE, QB_GAMES)
    a = team_row(feats, "g1", "A")
    assert a["elo_diff"] == 0 and a["off_epa"] == 0 and a["qb_epa"] == QB_PRIOR


def test_a_games_own_result_never_reaches_its_features():
    games = make_games()
    base = build_features(games, OFFENSE, QB_GAMES)
    games.loc[games["game_id"] == "g2", ["home_score", "away_score"]] = [0, 50]   # flip g2's result
    changed = build_features(games, OFFENSE, QB_GAMES)

    cols = ["off_pts", "off_epa", "qb_epa", "opp_def_pts", "elo_diff"]
    for team in ("A", "B"):                     # g2's own features are the same...
        pd.testing.assert_series_equal(team_row(base, "g2", team)[cols], team_row(changed, "g2", team)[cols])
    # ...but the next game sees the new result
    assert team_row(base, "g3", "A")["elo_diff"] != team_row(changed, "g3", "A")["elo_diff"]


def test_winner_gains_rating():
    feats = build_features(make_games(), OFFENSE, QB_GAMES)
    a_g2 = team_row(feats, "g2", "A")          # after A beat B 30-10
    assert a_g2["elo_diff"] > 0
    assert a_g2["off_pts"] > 22.5               # scored 30, above the league avg start
    assert a_g2["qb_epa"] > QB_PRIOR            # QB qa had a great game


def test_neutral_site_has_no_home_team():
    games = make_games()
    games.loc[0, "location"] = "Neutral"
    feats = build_features(games, OFFENSE, QB_GAMES)
    assert (feats[feats["game_id"] == "g1"]["is_home"] == 0).all()


def test_elo_shift_is_zero_sum_direction():
    assert elo_shift(1500, 1500, 7, neutral=True) > 0      # home won
    assert elo_shift(1500, 1500, -7, neutral=True) < 0     # home lost
    # an upset moves ratings more than an expected win by the same margin
    assert elo_shift(1400, 1600, 7, neutral=True) > elo_shift(1600, 1400, 7, neutral=True)


def test_new_season_regresses_ratings():
    games = make_games()
    games.loc[2, "season"] = 2026
    feats = build_features(games, OFFENSE, QB_GAMES)
    same_season = build_features(make_games(), OFFENSE, QB_GAMES)
    assert abs(team_row(feats, "g3", "A")["elo_diff"]) < abs(team_row(same_season, "g3", "A")["elo_diff"])


@pytest.mark.parametrize("missing", ["location", "home_qb_id"])
def test_optional_columns_can_be_missing(missing):
    games = make_games().drop(columns=[missing] + (["away_qb_id"] if missing == "home_qb_id" else []))
    assert len(build_features(games, OFFENSE)) == 6


# ---- v2 clues: matchups and injuries -------------------------------
from features import missing_snaps, offense_rates  # noqa: E402

SPLIT_OFFENSE = OFFENSE.assign(pass_epa=[8.0, -4.0, 2.0, 0.5], dropbacks=[35, 40, 33, 38],
                               rush_epa=[2.0, -1.0, 1.0, 0.5], carries=[25, 15, 29, 20],
                               sacks=[1, 4, 2, 3])


def test_offense_rates_split_pass_and_run():
    r = offense_rates(SPLIT_OFFENSE)[("g1", "A")]
    assert r["pass_epa_pp"] == pytest.approx(8 / 35)
    assert r["rush_epa_pp"] == pytest.approx(2 / 25)
    assert r["rush_rate"] == pytest.approx(25 / 60)
    assert r["sack_rate"] == pytest.approx(1 / 35)


def test_matchups_reflect_last_game_and_never_the_current_one():
    feats = build_features(make_games(), SPLIT_OFFENSE, QB_GAMES)
    a1, a2 = team_row(feats, "g1", "A"), team_row(feats, "g2", "A")
    assert a1["off_rush_epa"] == 0 and a1["rush_matchup"] == pytest.approx(0.43 * 0)
    assert a2["off_rush_epa"] > 0            # A ran well in g1
    assert a2["opp_def_rush_epa"] > 0        # B's defense gave up rushing EPA in g1


def test_missing_snaps_uses_only_earlier_games_and_status_weights():
    snaps = pd.DataFrame({
        "season": [2025] * 4, "week": [1, 2, 3, 3], "team": ["A"] * 4,
        "player_name": ["star", "star", "star", "backup"],
        "offense_pct": [1.0, 0.8, 0.0, 0.2], "defense_pct": [0.0] * 4,
    })
    injuries = pd.DataFrame({
        "season": [2025, 2025, 2025], "week": [3, 3, 3], "team": ["A"] * 3,
        "player_name": ["star", "backup", "qb1"], "position": ["WR", "WR", "QB"],
        "report_status": ["Out", "Questionable", "Out"],
    })
    m = missing_snaps(injuries, snaps).iloc[0]
    # star: avg of weeks 1-2 (0.9), Out = 1.0. his week 3 zero is ignored (thats the game itself)
    # backup: no earlier games -> 0. QBs get skipped
    assert m["off_missing"] == pytest.approx(0.9)
    assert m["def_missing"] == 0


def test_injuries_reach_the_right_team_and_side():
    missing = pd.DataFrame({"season": [2025], "week": [2], "team": ["B"],
                            "off_missing": [1.5], "def_missing": [0.7]})
    feats = build_features(make_games(), OFFENSE, QB_GAMES, missing)
    assert team_row(feats, "g2", "B")["off_missing"] == 1.5      # B's own offense is banged up
    assert team_row(feats, "g2", "A")["opp_def_missing"] == 0.7  # A is facing B's banged up defense
    assert team_row(feats, "g1", "B")["off_missing"] == 0        # other weeks dont change


def test_weather_ignored_indoors():
    games = make_games().assign(roof=["outdoors", "dome", "outdoors"], wind=[20, 20, None],
                                temp=[20, 20, 70])
    feats = build_features(games, OFFENSE)
    assert team_row(feats, "g1", "A")[["wind", "cold", "dome"]].tolist() == [20, 1, 0]
    assert team_row(feats, "g2", "A")[["wind", "cold", "dome"]].tolist() == [0, 0, 1]


# ---- v3: injuries weighted by production --------------------------
from features import yards_share  # noqa: E402


def test_yards_share_and_production_weighted_injuries():
    production = pd.DataFrame({
        "player_id": ["star", "role", "star", "role"], "season": [2025] * 4, "week": [1, 1, 2, 2],
        "team": ["A"] * 4, "scrimmage_yards": [150, 50, 90, 10],
    })
    share = yards_share(production)
    star_wk2 = share[(share.player_id == "star") & (share.week == 2)]["usual_share"].iloc[0]
    assert star_wk2 == pytest.approx((0.75 + 0.9) / 2)

    snaps = pd.DataFrame({"season": [2025] * 2, "week": [1, 2], "team": ["A"] * 2,
                          "player_name": ["star player"] * 2, "offense_pct": [0.6, 0.6],
                          "defense_pct": [0.0, 0.0]})
    injuries = pd.DataFrame({"season": [2025], "week": [3], "team": ["A"], "player_name": ["star player"],
                             "position": ["RB"], "report_status": ["Doubtful"], "gsis_id": ["star"]})
    m = missing_snaps(injuries, snaps, production).iloc[0]
    assert m["off_missing"] == pytest.approx(0.8 * 0.6)                   # by snaps: just a normal starter
    assert m["off_missing_prod"] == pytest.approx(0.8 * (0.75 + 0.9) / 2)  # by production: the star he actually is


def test_production_ignored_without_ids():
    injuries = pd.DataFrame({"season": [2025], "week": [3], "team": ["A"], "player_name": ["x"],
                             "position": ["WR"], "report_status": ["Out"]})
    snaps = pd.DataFrame({"season": [2025], "week": [2], "team": ["A"], "player_name": ["x"],
                          "offense_pct": [1.0], "defense_pct": [0.0]})
    m = missing_snaps(injuries, snaps, None).iloc[0]
    assert m["off_missing"] == 1.0 and m["off_missing_prod"] == 0

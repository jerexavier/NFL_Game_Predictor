# the scouts notebook
# goes through every game in order and keeps a running 'how good is this team rn' score.
# before each game it writes the scores down (those are the clues the model uses)
# and only AFTER the game does it update them, so a game can never peek at its own result
"""Turn the games table into pre-game features for the prediction model.

The one rule that matters most in sports modelling: a feature for a game may only
use information available BEFORE kickoff. If week 10's features accidentally
include week 10's result ("leakage"), the backtest looks brilliant and the model
is useless on real upcoming games.

This module enforces that by walking through the games in date order and keeping
a running "rating" for every team:

    for each game, in kickoff order:
        1. write down both teams' CURRENT ratings   -> these are the game's features
        2. if the game has been played, update both teams' ratings with the result

Step 1 always happens before step 2, so a game's own result can never reach its
features. tests/test_features.py checks this directly.

Ratings kept per team (all exponentially weighted, so recent games count more):

    off_pts / def_pts         points scored / allowed per game
    pass_off / pass_def       EPA per dropback gained / allowed  (passing game)
    rush_off / rush_def       EPA per carry gained / allowed     (running game)
    rush_rate                 share of plays that are runs (how run-heavy a team is)
    sack_off / sack_def       sacks allowed per dropback / sacks made per opponent dropback
    elo                       an Elo rating, updated by margin of victory

and one per quarterback:

    qb_epa    passing EPA per dropback, weighted toward recent games and shrunk
              toward backup level until the QB has a real sample

Matchup features put one side's offense against the other side's defense:
a run-heavy team facing a defense that leaks yards on the ground gets a high
rush_matchup; a QB facing a pass defense that allows a lot gets a high
qb_vs_pass_def. Injuries enter as the share of a unit's usual snaps that is
listed Out or Doubtful this week (see missing_snaps()). Weather enters as wind,
cold and dome flags.

At the start of each new season every rating is pulled part of the way back to
the league average ("regression to the mean"): rosters turn over, so last year's
numbers are only partly informative.

Everything here is plain pandas/Python with no database, so it is unit-testable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

# knobs for how fast ratings react and how much they reset each season.
# i picked these by hand using the backtest in model.py, if you change one
# just rerun python model.py to see what happens
ALPHA = 0.12            # how much the newest game counts in each running average (~8 game memory)
SEASON_CARRYOVER = 0.6  # how much of last seasons rating carries over to the new season
LEAGUE_PTS = 22.5       # starting point for points ratings
LEAGUE_RUSH_RATE = 0.43 # starting point for run share of plays
LEAGUE_SACK_RATE = 0.065  # starting point for sacks per dropback
ELO_K = 20.0            # how much one result moves an elo rating
ELO_HOME = 48.0         # home field advantage in elo points (about 1.7 points on the scoreboard)
QB_DECAY = 0.9          # after every QB game, older games count this much less
QB_PRIOR = -0.10        # EPA/dropback we assume for a QB we dont know yet (basically backup level)
QB_PRIOR_DROPBACKS = 150  # how many dropbacks it takes before his real numbers outweigh that guess

# how much each injury status counts toward "missing" (Out = def missing)
STATUS_WEIGHT = {"Out": 1.0, "Doubtful": 0.8, "Questionable": 0.25}

# the clues the model gets for each team in each game (model v3)
FEATURE_COLS = [
    "off_pts", "opp_def_pts",                     # scoring: own offense, opponent defense
    "qb_epa",                                     # starting QB quality
    "off_pass_epa", "opp_def_pass_epa",           # passing game: own offense vs their pass D
    "off_rush_epa", "opp_def_rush_epa",           # running game: own offense vs their run D
    "rush_matchup", "pass_matchup",               # same, weighted by how much this team runs/passes
    "qb_vs_pass_def",                             # this QB against this pass defense
    "sack_matchup",                               # leaky pass protection vs a strong pass rush
    "off_missing", "opp_def_missing",             # injuries: own offense, opponent defense (by snaps)
    "off_missing_prod",                           # injuries: share of own offense's yards that is out
    "elo_diff", "is_home", "rest_diff", "div_game", "games_played",
    "wind", "cold", "dome",                       # weather
]

# v2 clues (before injuries got weighted by production), kept to compare
FEATURE_COLS_V2 = [c for c in FEATURE_COLS if c != "off_missing_prod"]

# the original v1 clues, kept so model.py can show how much the new stuff helps
FEATURE_COLS_V1 = [
    "off_pts", "off_epa", "qb_epa", "opp_def_pts", "opp_def_epa",
    "elo_diff", "is_home", "rest_diff", "div_game", "games_played",
]


# one teams running ratings (scoring, passing, running, pass rush, elo)
@dataclass
class TeamRating:
    off_pts: float = LEAGUE_PTS
    def_pts: float = LEAGUE_PTS
    off_epa: float = 0.0
    def_epa: float = 0.0
    pass_off: float = 0.0
    pass_def: float = 0.0
    rush_off: float = 0.0
    rush_def: float = 0.0
    rush_rate: float = LEAGUE_RUSH_RATE
    sack_off: float = LEAGUE_SACK_RATE
    sack_def: float = LEAGUE_SACK_RATE
    elo: float = 1500.0
    season: int | None = None
    games_played: int = 0          # games played so far THIS season

    # new season: pull every rating partway back to average (rosters change)
    def start_season(self, season: int) -> None:
        if self.season is not None and self.season != season:
            k = SEASON_CARRYOVER
            self.off_pts = LEAGUE_PTS + k * (self.off_pts - LEAGUE_PTS)
            self.def_pts = LEAGUE_PTS + k * (self.def_pts - LEAGUE_PTS)
            for name in ("off_epa", "def_epa", "pass_off", "pass_def", "rush_off", "rush_def"):
                setattr(self, name, k * getattr(self, name))
            self.rush_rate = LEAGUE_RUSH_RATE + k * (self.rush_rate - LEAGUE_RUSH_RATE)
            self.sack_off = LEAGUE_SACK_RATE + k * (self.sack_off - LEAGUE_SACK_RATE)
            self.sack_def = LEAGUE_SACK_RATE + k * (self.sack_def - LEAGUE_SACK_RATE)
            self.elo = 1500.0 + k * (self.elo - 1500.0)
            self.games_played = 0
        self.season = season

    # after a game: nudge each rating toward what just happened
    def update(self, pts_for, pts_against, mine: dict | None, theirs: dict | None) -> None:
        """mine / theirs: this team's and the opponent's offensive line for the game
        (per-play numbers from offense_rates()), or None if the stats are missing."""
        self.off_pts = _nudge(self.off_pts, pts_for)
        self.def_pts = _nudge(self.def_pts, pts_against)
        if mine:
            self.off_epa = _nudge(self.off_epa, mine["epa_pp"])
            self.pass_off = _nudge(self.pass_off, mine["pass_epa_pp"])
            self.rush_off = _nudge(self.rush_off, mine["rush_epa_pp"])
            self.rush_rate = _nudge(self.rush_rate, mine["rush_rate"])
            self.sack_off = _nudge(self.sack_off, mine["sack_rate"])
        if theirs:   # the other teams offense is basically this teams defense
            self.def_epa = _nudge(self.def_epa, theirs["epa_pp"])
            self.pass_def = _nudge(self.pass_def, theirs["pass_epa_pp"])
            self.rush_def = _nudge(self.rush_def, theirs["rush_epa_pp"])
            self.sack_def = _nudge(self.sack_def, theirs["sack_rate"])
        self.games_played += 1


# move a running average a little toward a new value (skips blanks)
def _nudge(current: float, new) -> float:
    if new is None or (isinstance(new, float) and math.isnan(new)):
        return current
    return current + ALPHA * (new - current)


# how many elo points the winner takes from the loser (blowouts and upsets move it more)
def elo_shift(elo_home: float, elo_away: float, margin: float, neutral: bool) -> float:
    """Standard Elo with a margin-of-victory multiplier (the FiveThirtyEight NFL
    version): a 30-point blowout moves ratings more than a 1-point win, but the
    multiplier shrinks when a heavy favorite wins, so good teams can't farm
    rating points by beating bad ones.
    """
    diff = elo_home - elo_away + (0 if neutral else ELO_HOME)
    expected_home = 1 / (1 + 10 ** (-diff / 400))
    actual_home = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
    winner_diff = diff if margin > 0 else -diff
    mov_mult = math.log(abs(margin) + 1) * 2.2 / (winner_diff * 0.001 + 2.2)
    return ELO_K * mov_mult * (actual_home - expected_home)


# one QBs running rating, based on EPA per dropback
class QBRating:
    def __init__(self):
        self.epa = 0.0
        self.dropbacks = 0.0

    # the QBs current rating (assumes backup level until hes played enough)
    @property
    def value(self) -> float:
        return (self.epa + QB_PRIOR * QB_PRIOR_DROPBACKS) / (self.dropbacks + QB_PRIOR_DROPBACKS)

    # after a game: add in how this QB just played
    def update(self, epa: float, dropbacks: float) -> None:
        self.epa = QB_DECAY * self.epa + epa
        self.dropbacks = QB_DECAY * self.dropbacks + dropbacks


# turns each teams game totals into per play rates (EPA per dropback, per carry, etc)
def offense_rates(offense: pd.DataFrame) -> dict[tuple, dict]:
    """Returns {(game_id, team): {epa_pp, pass_epa_pp, rush_epa_pp, rush_rate, sack_rate}}.

    Columns other than game_id/team/off_epa/plays are optional, so older or
    hand-made test frames still work (the missing rates just stay unknown).
    """
    df = offense.copy()
    for col in ("pass_epa", "dropbacks", "rush_epa", "carries", "sacks"):
        if col not in df:
            df[col] = np.nan
    plays = df["plays"].where(df["plays"] > 0)
    db = df["dropbacks"].where(df["dropbacks"] > 0)
    car = df["carries"].where(df["carries"] > 0)
    df["epa_pp"] = df["off_epa"] / plays
    df["pass_epa_pp"] = df["pass_epa"] / db
    df["rush_epa_pp"] = df["rush_epa"] / car
    df["rush_rate"] = df["carries"] / (df["carries"] + df["dropbacks"]).where(lambda x: x > 0)
    df["sack_rate"] = df["sacks"] / db
    keep = ["epa_pp", "pass_epa_pp", "rush_epa_pp", "rush_rate", "sack_rate"]
    return {(r.game_id, r.team): {k: getattr(r, k) for k in keep} for r in df.itertuples(index=False)}


# injuries: how much of each units normal playing time and production is out this week
def missing_snaps(injuries: pd.DataFrame, snaps: pd.DataFrame,
                  production: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (season, week, team) with off_missing, def_missing and off_missing_prod.

    For every player on a team's injury report, look up how much he usually
    plays: his average share of snaps over his last 8 games BEFORE this week.
    Multiply by how likely he is to sit (Out 1.0, Doubtful 0.8, Questionable
    0.25) and add up, separately for offense and defense. Missing two full-time
    offensive starters gives off_missing of about 2.0.

    QBs are skipped because the QB rating already handles who starts.

    Snap share treats every starter the same, so a star and an average player
    count equally. off_missing_prod fixes that for skill players: each missing
    player's usual share of his team's yards from scrimmage (rushing + receiving,
    last 8 games), times the same status weight. Losing a running back who
    gains 35% of the offense's yards adds 0.35; a blocking tight end adds ~0.
    This needs `production` (player_id, season, week, team, scrimmage_yards)
    and a gsis_id column on the injury reports.
    """
    if injuries is None or snaps is None or injuries.empty or snaps.empty:
        return pd.DataFrame(columns=["season", "week", "team", "off_missing", "def_missing",
                                     "off_missing_prod"])

    sn = snaps[["season", "week", "team", "player_name", "offense_pct", "defense_pct"]].copy()
    sn["t"] = (sn["season"] * 100 + sn["week"]).astype(float)
    for col in ("offense_pct", "defense_pct"):
        sn[col] = pd.to_numeric(sn[col], errors="coerce")
    sn = sn.sort_values("t")
    grp = sn.groupby(["team", "player_name"])
    # rolling avg of the players last 8 games (merge_asof below only looks at games before this week)
    sn["usual_off"] = grp["offense_pct"].transform(lambda s: s.rolling(8, min_periods=1).mean())
    sn["usual_def"] = grp["defense_pct"].transform(lambda s: s.rolling(8, min_periods=1).mean())

    inj = injuries[injuries["report_status"].isin(STATUS_WEIGHT)
                   & (injuries["position"].fillna("") != "QB")].copy()
    inj["t"] = (inj["season"] * 100 + inj["week"]).astype(float) - 0.5   # has to be before this weeks game
    inj = inj.sort_values("t")
    merged = pd.merge_asof(inj, sn[["t", "team", "player_name", "usual_off", "usual_def"]],
                           on="t", by=["team", "player_name"], direction="backward")
    w = merged["report_status"].map(STATUS_WEIGHT)
    merged["off_missing"] = w * merged["usual_off"].fillna(0)
    merged["def_missing"] = w * merged["usual_def"].fillna(0)

    merged["off_missing_prod"] = 0.0
    if production is not None and not production.empty and "gsis_id" in merged:
        share = yards_share(production)
        prod = pd.merge_asof(merged.dropna(subset=["gsis_id"]).sort_values("t"),
                             share[["t", "team", "player_id", "usual_share"]],
                             on="t", left_by=["team", "gsis_id"], right_by=["team", "player_id"],
                             direction="backward")
        prod["off_missing_prod"] = prod["report_status"].map(STATUS_WEIGHT) * prod["usual_share"].fillna(0)
        merged = pd.concat([merged[merged["gsis_id"].isna()], prod.drop(columns=["player_id", "usual_share"])])

    cols = ["off_missing", "def_missing", "off_missing_prod"]
    return merged.groupby(["season", "week", "team"], as_index=False)[cols].sum()


# each players usual share of his teams yards from scrimmage (last 8 games)
def yards_share(production: pd.DataFrame) -> pd.DataFrame:
    """production: player_id, season, week, team, scrimmage_yards (one row per player-game).

    Returns the same rows plus `usual_share`: the player's average share of his
    team's scrimmage yards over his last 8 games up to and including that week.
    missing_snaps() only ever looks at weeks BEFORE the injury report.
    """
    df = production.copy()
    df["scrimmage_yards"] = pd.to_numeric(df["scrimmage_yards"], errors="coerce").fillna(0)
    team_total = df.groupby(["season", "week", "team"])["scrimmage_yards"].transform("sum")
    df["share"] = (df["scrimmage_yards"] / team_total.where(team_total > 0)).clip(lower=0).fillna(0)
    df["t"] = (df["season"] * 100 + df["week"]).astype(float)
    df = df.sort_values("t")
    df["usual_share"] = (df.groupby(["team", "player_id"])["share"]
                           .transform(lambda s: s.rolling(8, min_periods=1).mean()))
    return df


# the main loop: one row of clues per team per game, in date order
def build_features(games: pd.DataFrame, offense: pd.DataFrame,
                   qb_games: pd.DataFrame | None = None,
                   missing: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one row per team per game with pre-game features (and the result, when known).

    games    one row per game (columns from the `games` table)
    offense  one row per team per game: game_id, team, off_epa, plays and, when
             available, pass_epa, dropbacks, rush_epa, carries, sacks
             (the `team_game_offense` view)
    qb_games optional: one row per QB per game: player_id, game_id, passing_epa,
             dropbacks. Without it every QB gets the prior (useful in tests).
    missing  optional: output of missing_snaps(). Without it nobody is injured.

    Output columns: game_id, season, week, gameday, team, opponent, is_home,
    the FEATURE_COLS (and FEATURE_COLS_V1), and points_for / points_against
    (NaN for unplayed games). Each game appears twice, once from each side.
    """
    rates = offense_rates(offense)

    qb_by_game: dict[str, list[tuple]] = {}
    if qb_games is not None:
        for r in qb_games.itertuples(index=False):
            if pd.notna(r.passing_epa) and r.dropbacks and r.dropbacks > 0:
                qb_by_game.setdefault(r.game_id, []).append((r.player_id, r.passing_epa, r.dropbacks))

    miss = {}
    if missing is not None:
        has_prod = "off_missing_prod" in missing
        miss = {(r.season, r.week, r.team): (r.off_missing, r.def_missing,
                                             r.off_missing_prod if has_prod else 0.0)
                for r in missing.itertuples(index=False)}

    games = games.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    ratings: dict[str, TeamRating] = {}
    qbs: dict[str, QBRating] = {}
    rows = []

    for g in games.itertuples(index=False):
        home = ratings.setdefault(g.home_team, TeamRating())
        away = ratings.setdefault(g.away_team, TeamRating())
        home.start_season(g.season)
        away.start_season(g.season)
        neutral = getattr(g, "location", None) == "Neutral"
        div = bool(getattr(g, "div_game", False) or False)
        home_rest = _num(getattr(g, "home_rest", None), 7.0)
        away_rest = _num(getattr(g, "away_rest", None), 7.0)
        played = _is_num(g.home_score) and _is_num(g.away_score)
        roof = str(getattr(g, "roof", "") or "")
        indoors = roof in ("dome", "closed")
        wind = 0.0 if indoors else _num(getattr(g, "wind", None), 0.0)
        cold = int(not indoors and _num(getattr(g, "temp", None), 60.0) <= 35)

        # ---- 1. write down the ratings how they are BEFORE this game
        home_qb = getattr(g, "home_qb_id", None)
        away_qb = getattr(g, "away_qb_id", None)
        for team, opp_team, me, opp, qb_id, is_home, rest_diff, pf, pa in (
            (g.home_team, g.away_team, home, away, home_qb, 0 if neutral else 1, home_rest - away_rest,
             g.home_score, g.away_score),
            (g.away_team, g.home_team, away, home, away_qb, 0 if neutral else -1, away_rest - home_rest,
             g.away_score, g.home_score),
        ):
            qb = qbs.get(qb_id) if isinstance(qb_id, str) else None
            qb_epa = qb.value if qb else QB_PRIOR
            own_miss = miss.get((g.season, g.week, team), (0.0, 0.0, 0.0))
            opp_miss = miss.get((g.season, g.week, opp_team), (0.0, 0.0, 0.0))
            rows.append({
                "game_id": g.game_id, "season": g.season, "week": g.week, "gameday": g.gameday,
                "team": team, "opponent": opp_team,
                "off_pts": me.off_pts, "opp_def_pts": opp.def_pts,
                "off_epa": me.off_epa, "opp_def_epa": opp.def_epa,
                "qb_id": qb_id if isinstance(qb_id, str) else None,
                "qb_epa": qb_epa,
                "off_pass_epa": me.pass_off, "opp_def_pass_epa": opp.pass_def,
                "off_rush_epa": me.rush_off, "opp_def_rush_epa": opp.rush_def,
                # run heavy teams get more out of a bad run D, pass heavy teams out of a bad pass D
                "rush_matchup": me.rush_rate * (me.rush_off + opp.rush_def),
                "pass_matchup": (1 - me.rush_rate) * (me.pass_off + opp.pass_def),
                # "strength vs weakness": a good QB going against a bad pass defense
                "qb_vs_pass_def": (qb_epa - QB_PRIOR) * opp.pass_def,
                # bad pass protection vs a good pass rush (both above avg = more sacks)
                "sack_matchup": (me.sack_off - LEAGUE_SACK_RATE) + (opp.sack_def - LEAGUE_SACK_RATE),
                "off_missing": own_miss[0], "opp_def_missing": opp_miss[1],
                "off_missing_prod": own_miss[2],
                "elo_diff": me.elo - opp.elo, "is_home": is_home,
                "rest_diff": rest_diff, "div_game": int(div), "games_played": me.games_played,
                "wind": wind, "cold": cold, "dome": int(indoors),
                "points_for": pf if played else float("nan"),
                "points_against": pa if played else float("nan"),
            })

        # ---- 2. only now do we learn from the result (if the game happened)
        if played:
            h = rates.get((g.game_id, g.home_team))
            a = rates.get((g.game_id, g.away_team))
            shift = elo_shift(home.elo, away.elo, g.home_score - g.away_score, neutral)
            home.elo += shift
            away.elo -= shift
            home.update(g.home_score, g.away_score, h, a)
            away.update(g.away_score, g.home_score, a, h)
            for player_id, epa, dropbacks in qb_by_game.get(g.game_id, []):
                qbs.setdefault(player_id, QBRating()).update(epa, dropbacks)

    return pd.DataFrame(rows)


# small helpers: is this a real number or blank
def _is_num(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x)) and not pd.isna(x)


def _num(x, default: float) -> float:
    return float(x) if _is_num(x) else default

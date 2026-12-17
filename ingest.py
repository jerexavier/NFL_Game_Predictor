#!/usr/bin/env python3
# the loader
# grabs nfl data from nflverse, cleans it up and saves it into postgres
# you can rerun it whenever, it just updates rows that are already there instead of duplicating them
"""Load NFL data (nflverse, via nflreadpy) into PostgreSQL.

The whole pipeline is three steps:

    1. load_frames()  - download three DataFrames from nflverse (teams, games, weekly player stats)
    2. prepare()      - reshape them to match our schema (sql/01_schema.sql)
    3. upsert()       - write each one into Postgres with INSERT ... ON CONFLICT DO UPDATE

Safe to re-run: the schema is created if missing and every table is upserted,
so running it twice never duplicates rows. That property is called "idempotence"
and it matters because data pipelines get re-run all the time (new week of games,
a corrected stat, a crash halfway through).

Examples:
    python ingest.py                      # default is 2015-2026 (thats what model.py wants)
    python ingest.py --seasons 2023
    python ingest.py --seasons 2018-2024
    python ingest.py --seasons 2021,2023

The database connection comes from DATABASE_URL
(default: postgresql://nfl:nfl@localhost:5432/nfl).
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg  # psycopg 3 is the postgres driver for python

# where the database is (you can change it with the DATABASE_URL setting)
DEFAULT_DSN = "postgresql://nfl:nfl@localhost:5432/nfl"
# Path(__file__).parent is the folder this script is in, so it finds the schema file
# no matter where you run the script from
# the file that makes the tables
SCHEMA_FILE = Path(__file__).parent / "sql" / "01_schema.sql"

# ---------------------------------------------------------------------------
# column lists. these do 2 things:
#   (a) they pick which columns we keep from the nflverse data (it has way more than we need)
#   (b) theyre the ONLY thing that ever gets put straight into SQL text in upsert()
# since theyre hardcoded and not user input, building SQL strings from them is safe.
# anything that comes from the actual data goes through %s parameters,
# never string formatting
#
# names have to match sql/01_schema.sql exactly (order doesnt matter)
# ---------------------------------------------------------------------------
# columns we keep for each table, everything else from nflverse gets ignored
TEAM_COLS = ["team_abbr", "team_name", "team_nick", "team_conf", "team_division"]

GAME_COLS = [
    "game_id", "season", "game_type", "week", "gameday", "home_team", "away_team",
    "home_score", "away_score", "overtime", "roof", "surface", "temp", "wind",
    "spread_line", "total_line", "stadium",
    # added for the prediction model / betting stuff
    "location", "home_rest", "away_rest", "div_game",
    "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds",
    "over_odds", "under_odds", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name",
]

PLAYER_COLS = ["player_id", "display_name", "position"]

STAT_COLS = [
    "player_id", "game_id", "team", "opponent_team", "position",
    "completions", "attempts", "passing_yards", "passing_tds",
    "passing_interceptions", "sacks_suffered", "passing_epa", "passing_cpoe",
    "carries", "rushing_yards", "rushing_tds", "rushing_epa",
    "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_epa",
    "fantasy_points_ppr",
]


# weekly injury reports and snap counts (who plays and how much). the model uses these
# to figure out how much of a teams normal lineup is missing each week
INJURY_COLS = ["season", "game_type", "week", "team", "player_name", "position", "report_status",
               "gsis_id"]   # gsis_id = the same player id player_game_stats uses
SNAP_COLS = ["game_id", "pfr_player_id", "season", "week", "team", "player_name", "position",
             "offense_pct", "defense_pct"]


# turns something like '2020-2024' into a list of years
def parse_seasons(text: str) -> list[int]:
    """Turn '2023', '2020-2024', or '2021,2023' into a sorted list of seasons.

    Used as the `type=` of the --seasons argparse option, so argparse calls it
    on the raw string and reports a ValueError as a nice usage error.
    A set is used while parsing so duplicates ('2021,2021') collapse to one.
    """
    seasons: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:                                   # a range like 2020-2024
            lo_text, hi_text = part.split("-", 1)
            lo, hi = int(lo_text), int(hi_text)
            if lo > hi:
                raise ValueError(f"bad season range: {part}")
            seasons.update(range(lo, hi + 1))             # range() doesnt include the end so +1
        else:                                             # just one season like 2023
            seasons.add(int(part))
    return sorted(seasons)


# turns a pandas table into plain rows the database can take
def to_rows(df: pd.DataFrame, cols: list[str]) -> list[tuple]:
    """Convert a DataFrame to plain Python tuples, with NaN/NA turned into None (SQL NULL).

    Two things have to happen before pandas data can go into Postgres:

    1. Missing values: pandas represents them as NaN (float) or pd.NA, neither of
       which the database driver understands. SQL's "missing" is NULL, which in
       Python is None. `frame.where(frame.notna(), None)` keeps every real value
       and replaces every missing one with None.

    2. Types: pandas stores numbers as numpy types (numpy.int64 etc.). The driver
       only knows how to send plain Python int/float/str. `.astype(object)` is the
       trick that unwraps every cell into its plain Python equivalent.

    The result is a list of tuples, one per row, in the same order as `cols`,
    which is exactly what cursor.executemany() wants.
    """
    frame = df[cols].astype(object)
    frame = frame.where(frame.notna(), None)
    return [tuple(row) for row in frame.itertuples(index=False, name=None)]


# saves rows. new ones get inserted, ones that already exist get updated
def upsert(cur, table: str, df: pd.DataFrame, cols: list[str], pk: list[str]) -> int:
    """INSERT ... ON CONFLICT DO UPDATE for every row. Table and column names are constants above.

    "Upsert" = update-or-insert. The generated SQL looks like:

        INSERT INTO games (game_id, season, ..., stadium)
        VALUES (%s, %s, ..., %s)
        ON CONFLICT (game_id) DO UPDATE SET season = EXCLUDED.season, ..., stadium = EXCLUDED.stadium

    Postgres tries the INSERT; if a row with the same primary key already exists
    (a "conflict"), it instead updates that row with the new values. EXCLUDED is
    Postgres' name for "the row we tried to insert". The primary-key columns are
    left out of the SET list because they are, by definition, already equal.

    This is what makes the whole script safe to re-run.

    Returns the number of rows sent, for the summary line at the end.
    """
    if df.empty:
        return 0
    placeholders = ", ".join(["%s"] * len(cols))                          # "%s, %s, %s, ..."
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in pk)
    sql = (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
        f"ON CONFLICT ({', '.join(pk)}) DO UPDATE SET {updates}"
    )
    rows = to_rows(df, cols)
    # executemany sends the same statement once per row. psycopg 3 batches them
    # behind the scenes so 90k rows takes a few seconds instead of minutes
    cur.executemany(sql, rows)
    return len(rows)


# downloads the raw data (teams, schedule, player stats)
def load_frames(seasons: list[int]):
    """Download the data from nflverse. Imported lazily so tests don't need the network.

    nflreadpy returns Polars DataFrames; `.to_pandas()` converts them because the
    rest of this script (and most tutorials) use pandas.

    The three datasets:
      teams    - one row per franchise (abbreviation, full name, conference, division)
      games    - the schedule: one row per game, with scores and betting lines
      stats    - weekly player stats: one row per player per game (summary_level="week")
    """
    import nflreadpy as nfl  # imported here instead of at the top so pytest works offline

    print(f"Downloading nflverse data for seasons {seasons[0]}-{seasons[-1]} ...")
    teams = nfl.load_teams().to_pandas()
    games = nfl.load_schedules(seasons=seasons).to_pandas()
    stats = nfl.load_player_stats(seasons=seasons, summary_level="week").to_pandas()
    return teams, games, stats


# cleans the raw data so it fits our tables
def prepare(teams: pd.DataFrame, games: pd.DataFrame, stats: pd.DataFrame):
    """Shape the raw nflverse frames to match the schema.

    Three small cleanups:

    1. `overtime` arrives as 0/1/NaN; the schema wants a NOT NULL boolean, so
       missing -> 0 -> False.

    2. Stats rows with no player_id can't be stored (player_id is half of the
       primary key), so they are dropped. There are only a handful.

    3. There is no separate "players" dataset, so the players table is *derived*
       from the stats: group all of a player's rows by id and keep the most recent
       name and position. Sorting by (season, week) first is what makes "last"
       mean "most recent", so a player who changed position (or whose name is
       spelled differently in older data) ends up with their current values.
    """
    games = games.copy()                       # dont mess with the original frame
    games["overtime"] = games["overtime"].fillna(0).astype(int).astype(bool)
    # div_game comes in as 0/1 like overtime. keep NaN as NULL but store real true/false
    if "div_game" in games:
        games["div_game"] = games["div_game"].map({1: True, 0: False})

    # rows with no player id cant be keyed so drop them
    stats = stats[stats["player_id"].notna()].copy()

    # most recent name/position for each player in the seasons we loaded
    players = (
        stats.sort_values(["season", "week"])
        .groupby("player_id", as_index=False)
        .agg(display_name=("player_display_name", "last"), position=("position", "last"))
    )
    return teams, games, players, stats


# downloads injury reports and snap counts (separate so tests can skip them)
def load_availability(seasons: list[int]):
    """Injury reports exist from 2009 and snap counts from 2012, so any season we load has both."""
    import nflreadpy as nfl

    injuries = nfl.load_injuries(seasons=seasons).to_pandas()
    snaps = nfl.load_snap_counts(seasons=seasons).to_pandas()
    return injuries, snaps


# cleans the injury and snap data so it fits our tables
def prepare_availability(injuries: pd.DataFrame, snaps: pd.DataFrame):
    """Keep one row per player per report / per game, with a matching player_name column.

    Injury reports and snap counts come from different sources with different
    player ids (NFL GSIS ids vs Pro Football Reference ids), so the two are joined
    on team + a cleaned-up name instead. normalize_name() strips punctuation and
    suffixes, so "Marvin Harrison Jr." and "Marvin Harrison" match.
    """
    inj = injuries.rename(columns={"full_name": "player_name"}).copy()
    inj = inj[inj["player_name"].notna() & inj["report_status"].notna()]
    inj["player_name"] = inj["player_name"].map(normalize_name)
    inj = inj.drop_duplicates(["season", "game_type", "week", "team", "player_name"])

    sn = snaps.rename(columns={"player": "player_name"}).copy()
    sn = sn[sn["pfr_player_id"].notna()]
    sn["player_name"] = sn["player_name"].map(normalize_name)
    sn = sn.drop_duplicates(["game_id", "pfr_player_id"])
    return inj, sn


# "Marvin Harrison Jr." -> "marvin harrison" so names from different sources match up
def normalize_name(name: str) -> str:
    words = "".join(c for c in str(name).lower() if c.isalnum() or c == " ").split()
    return " ".join(w for w in words if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


# runs the whole thing: download -> clean -> save
def main() -> int:
    parser = argparse.ArgumentParser(description="Load NFL data into PostgreSQL.")
    parser.add_argument("--seasons", type=parse_seasons, default=parse_seasons("2015-2026"),
                        help="e.g. 2023, 2020-2024, or 2021,2023 (default: 2015-2026)")
    parser.add_argument("--dsn", default=os.environ.get("DATABASE_URL", DEFAULT_DSN),
                        help="PostgreSQL connection string (default: $DATABASE_URL)")
    args = parser.parse_args()

    teams, games, stats = load_frames(args.seasons)
    teams, games, players, stats = prepare(teams, games, stats)
    injuries, snaps = prepare_availability(*load_availability(args.seasons))

    # load order matters bc the foreign keys point from stats -> games/players/teams.
    # postgres would reject a stats row if its game_id isnt in games yet,
    # so parents go in first: teams, then games and players, then stats.
    #
    # everything happens in ONE transaction. if something fails halfway (bad data,
    # lost connection), the with block rolls back and the database stays exactly how
    # it was. if everything works, leaving the block commits it
    with psycopg.connect(args.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_FILE.read_text())     # CREATE TABLE IF NOT EXISTS ... (does nothing after the first run)
            n_teams = upsert(cur, "teams", teams, TEAM_COLS, ["team_abbr"])
            n_games = upsert(cur, "games", games, GAME_COLS, ["game_id"])
            n_players = upsert(cur, "players", players, PLAYER_COLS, ["player_id"])
            n_stats = upsert(cur, "player_game_stats", stats, STAT_COLS, ["player_id", "game_id"])
            n_inj = upsert(cur, "injury_reports", injuries, INJURY_COLS,
                           ["season", "game_type", "week", "team", "player_name"])
            snaps = snaps[snaps["game_id"].isin(set(games["game_id"]))]   # foreign key needs the game to exist
            n_snaps = upsert(cur, "snap_counts", snaps, SNAP_COLS, ["game_id", "pfr_player_id"])
        # leaving the with psycopg.connect block commits everything

    print(f"teams: {n_teams} | games: {n_games} | players: {n_players} | player_game_stats: {n_stats} "
          f"| injury_reports: {n_inj} | snap_counts: {n_snaps}")
    return 0


if __name__ == "__main__":
    # sys.exit(main()) turns the return value into the exit code (0 = worked),
    # which is what the terminal and CI check
    sys.exit(main())

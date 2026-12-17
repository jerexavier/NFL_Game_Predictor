# the waiter
# other programs ask for data at a web address (like /predictions?week=14)
# and this looks it up in the database and sends it back as JSON
"""Small read-only REST API over the NFL stats database.

How a request flows through this file:

    browser / curl  ->  FastAPI matches the URL to a function below
                    ->  FastAPI validates the query parameters (types, ranges)
                    ->  the function runs ONE SQL query through run_query()
                    ->  the rows come back as dicts and FastAPI turns them into JSON

Run it:
    uvicorn api:app --reload
Then open http://127.0.0.1:8000/docs for interactive documentation.
(FastAPI generates that docs page automatically from the function signatures
and docstrings in this file; nothing extra is needed.)
"""
import math
import os
from typing import Literal

import psycopg
from fastapi import FastAPI, HTTPException, Query
from psycopg.rows import dict_row

import betting
import board

# same idea as ingest.py: the environment variable wins, if theres none it uses the
# docker-compose default. never hardcode real passwords in the code
# where the database is
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://nfl:nfl@localhost:5432/nfl")

# make the web app
app = FastAPI(title="NFL Stats API", version="0.2.0")


# ask the database one question safely and return the rows
def run_query(sql: str, params: tuple = ()) -> list[dict]:
    """Open a short-lived connection and return rows as dicts. Parameters are always bound, never formatted in.

    - `row_factory=dict_row` makes each row a {"column_name": value} dict instead of a
      tuple, which is what FastAPI needs to serialize it to JSON with named fields.
    - The `%s` placeholders in the SQL are filled in by the *driver*, which escapes
      them properly. Building the query with f-strings instead would allow SQL
      injection (a user passing `'; DROP TABLE games; --` as a search term).
    - A new connection per request is the simplest correct thing for an app this
      size. A production API would use a connection pool (psycopg_pool) instead.
    """
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        return conn.execute(sql, params).fetchall()


# is the API up and can it reach the database
@app.get("/health")
def health():
    """Liveness check: proves the API is up AND can reach the database."""
    run_query("SELECT 1")
    return {"status": "ok"}


# search players by name
@app.get("/players")
def search_players(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=100)):
    """Find players by (partial) name.

    `Query(..., min_length=2)` means: required (the `...`), and FastAPI rejects
    anything shorter than 2 characters with a 422 before this function even runs.
    `limit` is clamped to 1..100 the same way, so nobody can ask for every row.

    The search lower-cases both sides so "MAHOMES" matches "Patrick Mahomes".
    The `%...%` wildcards go in the *parameter*, not the SQL text, so they are
    still passed through the driver safely. There is an index on
    lower(display_name) in the schema that matches this exact expression.
    """
    return run_query(
        "SELECT player_id, display_name, position FROM players "
        "WHERE lower(display_name) LIKE %s ORDER BY display_name LIMIT %s",
        (f"%{q.lower()}%", limit),
    )


# one players season totals
@app.get("/players/{player_id}/seasons")
def player_seasons(player_id: str):
    """Regular-season totals for one player, one row per season.

    `{player_id}` in the route is a *path parameter*: FastAPI pulls it out of the
    URL and passes it in as the argument. Season/week live on `games`, so the
    stats table is joined to it, filtered to regular season, and summed per season.
    """
    rows = run_query(
        """
        SELECT g.season,
               COUNT(*)                        AS games,
               SUM(s.passing_yards)            AS passing_yards,
               SUM(s.passing_tds)              AS passing_tds,
               SUM(s.passing_interceptions)    AS interceptions,
               SUM(s.rushing_yards)            AS rushing_yards,
               SUM(s.receiving_yards)          AS receiving_yards
        FROM player_game_stats s
        JOIN games g USING (game_id)
        WHERE s.player_id = %s AND g.game_type = 'REG'
        GROUP BY g.season
        ORDER BY g.season
        """,
        (player_id,),
    )
    # an empty result almost always means the id was typed wrong, so send a real 404
    # instead of just returning []
    if not rows:
        raise HTTPException(status_code=404, detail="No stats found for that player id")
    return rows


# one teams record and against the spread results each season
@app.get("/teams/{team}/seasons")
def team_seasons(team: str):
    """Regular-season record, scoring, and against-the-spread results per season (team_games view).

    `team_games` (defined in sql/01_schema.sql) already shows every game from each
    team's point of view, so this is a plain GROUP BY with no UNION or CASE needed
    to figure out which side the team was on.

    The `(condition)::int` pattern turns a boolean into 1/0 so SUM() counts how
    many rows satisfy it; it is Postgres' idiomatic "count where".
    `favored_by` is positive when the team was favored, so a team "covers" when
    its actual margin beats that number.
    """
    rows = run_query(
        """
        SELECT season,
               SUM((points_for > points_against)::int)                         AS wins,
               SUM((points_for < points_against)::int)                         AS losses,
               SUM((points_for = points_against)::int)                         AS ties,
               ROUND(AVG(points_for), 1)::float8                               AS avg_points_for,
               ROUND(AVG(points_against), 1)::float8                           AS avg_points_against,
               SUM(((points_for - points_against) > favored_by)::int)          AS covers,
               SUM(((points_for - points_against) < favored_by)::int)          AS fails_to_cover
        FROM team_games
        WHERE team = %s AND points_for IS NOT NULL
        GROUP BY season
        ORDER BY season
        """,
        (team.upper(),),    # abbreviations are saved in caps, but "kc" works too not just "KC"
    )
    if not rows:
        raise HTTPException(status_code=404, detail="No games found for that team abbreviation")
    return rows


# best QBs of a season by efficiency
@app.get("/leaders/passing")
def passing_leaders(
    season: int = Query(..., ge=1999),
    limit: int = Query(10, ge=1, le=100),
    min_attempts: int = Query(200, ge=0),
):
    """Top passers of a regular season, ranked by EPA per attempt (qb_season_totals view).

    EPA (expected points added) per attempt is a better efficiency measure than
    raw yards because it accounts for down, distance and field position.
    `min_attempts` keeps backups who threw 20 great passes off the leaderboard.

    The heavy lifting (joins, sums, rate stats) lives in the `qb_season_totals`
    view, so this query and sql/02_queries.sql query 1 can't drift apart.
    `::float8` casts Postgres NUMERIC to a plain float so it serializes as a JSON
    number rather than a string.
    """
    return run_query(
        """
        SELECT player_id, display_name, games, attempts, passing_yards, passing_tds, interceptions,
               epa_per_attempt::float8 AS epa_per_attempt,
               ROUND(100 * completion_pct, 1)::float8 AS completion_pct
        FROM qb_season_totals
        WHERE season = %s AND attempts >= %s
        ORDER BY epa_per_attempt DESC
        LIMIT %s
        """,
        (season, min_attempts, limit),
    )


# ---------------------------------------------------------------------------
# predictions and betting (v0.2). these read the game_predictions table that
# model.py fills, so run python model.py after each ingest to update it
# ---------------------------------------------------------------------------
# makes values JSON friendly (blanks become null, floats get rounded)
def _clean(value):
    """NaN isn't valid JSON; send null instead. Also round floats for readability."""
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    return value


# load a weeks predictions (defaults to the next week coming up)
def _board(season: int | None, week: int | None):
    with psycopg.connect(DATABASE_URL) as conn:
        if season is None or week is None:
            nxt = board.next_week(conn)
            if nxt is None:
                raise HTTPException(status_code=404, detail="No upcoming games in the database")
            season, week = season or nxt[0], week or nxt[1]
        return board.load_board(conn, season, week)


# this weeks predicted scores, win chances and edges
@app.get("/predictions")
def predictions(season: int | None = Query(None, ge=1999), week: int | None = Query(None, ge=1, le=22)):
    """Projected scores, win probabilities and edges vs the market for one week.

    Leave season/week out to get the next week with unplayed games.
    `spread_edge` is the projected home margin minus the market spread: positive
    means the model likes the home side more than the market does.
    """
    df = _board(season, week)
    if df.empty:
        raise HTTPException(status_code=404, detail="No predictions for that week; run model.py")
    cols = ["game_id", "gameday", "home_team", "away_team", "home_qb_name", "away_qb_name",
            "home_proj", "away_proj", "proj_margin", "proj_total", "home_win_prob",
            "spread_line", "total_line", "home_moneyline", "away_moneyline", "market_home_prob",
            "spread_edge", "total_edge", "home_cover_prob", "over_prob", "home_score", "away_score"]
    return [{c: _clean(v) for c, v in row.items()} for row in df[cols].to_dict("records")]


# is this bet actually worth it and how much should i bet
@app.get("/bets/evaluate")
def evaluate_bet(
    game_id: str,
    market: Literal["moneyline", "spread", "total"],
    side: Literal["home", "away", "over", "under"],
    odds: float = Query(..., description="American odds your book offers, e.g. -110 or +135"),
    line: float | None = Query(None, description="Your book's spread/total, if it differs (home-favored positive)"),
    bankroll: float = Query(0, ge=0),
    model_weight: float = Query(0.3, ge=0, le=1, description="Trust in the model vs the market (0-1)"),
    kelly: float = Query(0.25, gt=0, le=1, description="Fraction of full Kelly to stake"),
):
    """Price one bet: win probability, break-even, expected value and a suggested stake.

    The probability used is a blend of the model and the market's no-vig price
    (see `model_weight`), because the backtest shows the market is the more
    accurate of the two. Stakes are fractional Kelly, capped at 3% of bankroll.
    """
    if (market == "total") != (side in ("over", "under")):
        raise HTTPException(status_code=422, detail="Use side over/under for totals and home/away otherwise")
    try:
        betting.american_to_decimal(odds)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    with psycopg.connect(DATABASE_URL) as conn:
        season_week = conn.execute("SELECT season, week FROM games WHERE game_id = %s", (game_id,)).fetchone()
        if season_week is None:
            raise HTTPException(status_code=404, detail="Unknown game_id")
        df = board.load_board(conn, *season_week)
    df = df[df["game_id"] == game_id]
    if df.empty:
        raise HTTPException(status_code=404, detail="No prediction for that game; run model.py")
    row = df.iloc[0]
    model_p, market_p = board.side_probability(row, market, side, line)
    p = betting.blend_prob(model_p, market_p, model_weight)
    result = betting.evaluate_bet(p, odds, bankroll, kelly_mult=kelly)
    result.update({"game_id": game_id, "market": market, "side": side, "pure_model_prob": model_p,
                   "market_prob": market_p, "model_weight": model_weight})
    return {k: _clean(v) for k, v in result.items()}


# the models report card
@app.get("/model/backtest")
def model_backtest():
    """Walk-forward results: model vs market accuracy, and flat-bet results by edge threshold."""
    import model  # imported here so the rest of the API starts without loading scikit-learn

    with psycopg.connect(DATABASE_URL) as conn:
        graded = model.load_graded(conn)
    if graded.empty:
        raise HTTPException(status_code=404, detail="No graded predictions; run model.py")
    acc = model.accuracy_table(graded).reset_index(names="season")
    acc["season"] = acc["season"].astype(str)
    bets = model.betting_backtest(graded)
    return {
        "accuracy": [{k: _clean(float(v) if hasattr(v, "item") else v) for k, v in r.items()}
                     for r in acc.to_dict("records")],
        "betting": [{k: _clean(float(v) if hasattr(v, "item") and not isinstance(v, str) else v)
                     for k, v in r.items()} for r in bets.to_dict("records")],
    }

# the scoreboard builder
# puts the models predictions next to the betting lines and finds where they disagree.
# the API and dashboard both use this so they always show the same numbers
"""The "betting board": stored predictions joined to the market lines, with edges worked out.

Shared by api.py and dashboard.py so both show exactly the same numbers.
"""
from __future__ import annotations

import math

import pandas as pd

import betting

# predictions + betting lines for one week
BOARD_SQL = """
SELECT g.game_id, g.season, g.week, g.gameday, g.home_team, g.away_team,
       g.home_qb_name, g.away_qb_name, g.home_score, g.away_score,
       g.spread_line, g.total_line, g.home_moneyline, g.away_moneyline,
       g.home_spread_odds, g.away_spread_odds, g.over_odds, g.under_odds,
       p.home_proj, p.away_proj, p.proj_margin, p.proj_total, p.home_win_prob,
       p.margin_sd, p.total_sd, p.model_version, p.trained_through
FROM game_predictions p
JOIN games g USING (game_id)
WHERE g.season = %s AND g.week = %s
ORDER BY g.gameday, g.game_id
"""

# finds the next week that still has games left
NEXT_WEEK_SQL = """
SELECT season, week FROM games
WHERE home_score IS NULL
ORDER BY gameday, game_id
LIMIT 1
"""

# columns that should be treated as numbers
NUMERIC = ["home_score", "away_score", "spread_line", "total_line", "home_moneyline", "away_moneyline",
           "home_spread_odds", "away_spread_odds", "over_odds", "under_odds", "home_proj", "away_proj",
           "proj_margin", "proj_total", "home_win_prob", "margin_sd", "total_sd"]


# what season and week is up next
def next_week(conn) -> tuple[int, int] | None:
    row = conn.execute(NEXT_WEEK_SQL).fetchone()
    return (row[0], row[1]) if row else None


# load one weeks games, predictions and lines
def load_board(conn, season: int, week: int) -> pd.DataFrame:
    cur = conn.execute(BOARD_SQL, (season, week))
    df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    if df.empty:
        return df
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="coerce")
    return enrich(df)


# add the markets chances and how much the model disagrees with them
def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add market probabilities and the model's disagreement with the market."""
    df = df.copy()
    df["market_home_prob"] = [
        betting.no_vig_probs(h, a)[0] if pd.notna(h) and pd.notna(a) else math.nan
        for h, a in zip(df["home_moneyline"], df["away_moneyline"])
    ]
    # spread edge in points: positive = model likes the HOME team more than the market does
    df["spread_edge"] = df["proj_margin"] - df["spread_line"]
    df["total_edge"] = df["proj_total"] - df["total_line"]
    df["home_cover_prob"] = [
        betting.spread_cover_prob(m, s, sd, "home") if pd.notna(s) else math.nan
        for m, s, sd in zip(df["proj_margin"], df["spread_line"], df["margin_sd"])
    ]
    df["over_prob"] = [
        betting.prob_margin_above(t, line, sd) if pd.notna(line) else math.nan
        for t, line, sd in zip(df["proj_total"], df["total_line"], df["total_sd"])
    ]
    return df


# chance one side of a bet wins: (what the model thinks, what the market thinks)
def side_probability(row, market: str, side: str, line: float | None = None) -> tuple[float, float | None]:
    """(model probability, market no-vig probability or None) for one side of one bet.

    `line` overrides the stored spread/total, so a user can price the number their
    own sportsbook is offering (lines move during the week and differ between books).
    For spreads and totals the market's no-vig view is taken as 50/50: books set
    those lines so each side is about equally likely.
    """
    if market == "moneyline":
        p = row["home_win_prob"] if side == "home" else 1 - row["home_win_prob"]
        mkt = row["market_home_prob"]
        mkt = None if pd.isna(mkt) else (mkt if side == "home" else 1 - mkt)
        return p, mkt
    if market == "spread":
        spread = row["spread_line"] if line is None else line
        return betting.spread_cover_prob(row["proj_margin"], spread, row["margin_sd"], side), 0.5
    if market == "total":
        total = row["total_line"] if line is None else line
        p_over = betting.prob_margin_above(row["proj_total"], total, row["total_sd"])
        return (p_over if side == "over" else 1 - p_over), 0.5
    raise ValueError(f"unknown market: {market}")

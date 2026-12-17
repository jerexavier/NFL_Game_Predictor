#!/usr/bin/env python3
# the predictor
# learns from old games to predict each teams score, turns that into win chances,
# tests itself fairly (each season only gets predicted using seasons before it),
# saves the predictions to the database and prints a report card vs vegas
"""Train the game model, backtest it honestly, and write predictions to Postgres.

What the model does
-------------------
For every game it projects each team's points, then turns the two projections
into everything a bettor needs:

    projected score   home_proj, away_proj         (ridge regression, below)
    projected margin  home_proj - away_proj
    win probability   P(margin > 0), treating the real margin as
                      Normal(projected margin, margin_sd)
    cover / over      the same normal curve, evaluated at the spread or total line

The regression is trained on team-perspective rows (each game appears twice,
once per side) to predict "points this team scores" from this team's offense,
the opponent's defense, Elo, home field, rest and division game. Ridge (linear
regression with a small penalty) was chosen because it is fast, hard to overfit
with ~6,000 rows, and its coefficients can be read and sanity-checked.

How it is tested: walk-forward backtest
---------------------------------------
For each season S, the model is trained ONLY on seasons before S and then
predicts every game of S. That is exactly the situation you are in when betting
(you never get to train on the future), so the backtest numbers are an honest
estimate of live performance. The model is then compared with the betting
market's own numbers (closing spread and moneylines) on the same games.

Usage
-----
    python model.py              # backtest + save predictions + print the report
    python model.py --report-only  # just print the report from saved predictions

Needs a loaded database:  python ingest.py --seasons 2015-2026
(more history = more training data; the first loaded season is only used to
warm up the team ratings).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
import psycopg
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import betting
from features import FEATURE_COLS, FEATURE_COLS_V1, FEATURE_COLS_V2, build_features, missing_snaps
from ingest import normalize_name

# settings: model name, database address, how much history it needs first
MODEL_VERSION = "ridge-v3"
DEFAULT_DSN = os.environ.get("DATABASE_URL", "postgresql://nfl:nfl@localhost:5432/nfl")
MIN_TRAIN_SEASONS = 2       # needs at least this many full seasons before it backtests one

# the columns we save for each prediction
PRED_COLS = ["game_id", "model_version", "trained_through", "home_proj", "away_proj",
             "proj_margin", "proj_total", "home_win_prob", "margin_sd", "total_sd"]


# ---------------------------------------------------------------------------
# data stuff
# ---------------------------------------------------------------------------
# runs a SQL query and gives back a pandas table
def fetch_df(conn, sql: str, params: tuple = ()) -> pd.DataFrame:
    cur = conn.execute(sql, params)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


# pulls everything the model needs from the database
def load_inputs(conn, outs: list[str] = (), playing: list[str] = ()
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    games = fetch_df(conn, "SELECT * FROM games")
    offense = fetch_df(conn, "SELECT * FROM team_game_offense")
    for col in ("home_score", "away_score", "home_rest", "away_rest", "spread_line", "total_line",
                "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds",
                "over_odds", "under_odds", "temp", "wind"):
        games[col] = pd.to_numeric(games[col], errors="coerce")
    for col in offense.columns.drop(["game_id", "team"]):
        offense[col] = pd.to_numeric(offense[col], errors="coerce")
    injuries = fetch_df(conn, "SELECT season, week, team, player_name, position, report_status, gsis_id "
                              "FROM injury_reports")
    snaps = fetch_df(conn, "SELECT season, week, team, player_name, offense_pct, defense_pct "
                           "FROM snap_counts")
    production = fetch_df(conn, """
        SELECT s.player_id, g.season, g.week, s.team,
               COALESCE(s.rushing_yards, 0) + COALESCE(s.receiving_yards, 0) AS scrimmage_yards
        FROM player_game_stats s JOIN games g USING (game_id)
    """)
    if outs or playing:
        injuries = apply_overrides(conn, injuries, outs, playing)
    missing = missing_snaps(injuries, snaps, production)
    qb_games = fetch_df(conn, """
        SELECT player_id, game_id, passing_epa,
               COALESCE(attempts, 0) + COALESCE(sacks_suffered, 0) AS dropbacks
        FROM player_game_stats
        WHERE position = 'QB' AND attempts > 0
    """)
    qb_games["passing_epa"] = pd.to_numeric(qb_games["passing_epa"], errors="coerce")
    return games, offense, qb_games, missing


# ---------------------------------------------------------------------------
# fit / predict
# ---------------------------------------------------------------------------
# the actual model: predicts points, then win/cover/over chances
class GameModel:
    """Ridge regression for team points + the outcome spread needed for probabilities."""

    def __init__(self, feature_cols: list[str] = FEATURE_COLS, alpha: float = 1.0):
        self.cols = feature_cols
        self.reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        self.margin_sd = 13.5   # gets replaced by the real training errors in fit()
        self.total_sd = 13.5

    # learn from old games and measure how far off the guesses usually are
    def fit(self, team_rows: pd.DataFrame) -> "GameModel":
        rows = team_rows.dropna(subset=["points_for"])
        self.reg.fit(rows[self.cols], rows["points_for"])
        # how wrong are the projections game by game? that spread becomes
        # how wide the bell curve is for every probability
        games = self._pair(rows.assign(proj=self.reg.predict(rows[self.cols])))
        self.margin_sd = float(np.std(games["actual_margin"] - games["proj_margin"]))
        self.total_sd = float(np.std(games["actual_total"] - games["proj_total"]))
        self.trained_through = pd.to_datetime(rows["gameday"]).max().date()
        return self

    # predict scores and win chances
    def predict(self, team_rows: pd.DataFrame) -> pd.DataFrame:
        games = self._pair(team_rows.assign(proj=self.reg.predict(team_rows[self.cols])))
        games["home_win_prob"] = [betting.prob_margin_above(m, 0, self.margin_sd)
                                  for m in games["proj_margin"]]
        games["margin_sd"] = self.margin_sd
        games["total_sd"] = self.total_sd
        games["model_version"] = MODEL_VERSION
        games["trained_through"] = self.trained_through
        return games

    @staticmethod
    # glue each games 2 team rows back into one home vs away row
    def _pair(rows: pd.DataFrame) -> pd.DataFrame:
        """Join the two team rows of each game back into one home/away row.

        The home row is the one with is_home = 1; at neutral sites (is_home = 0
        for both) the listed home team is whichever row comes first.
        """
        rows = rows.sort_values(["game_id", "is_home"], ascending=[True, False])
        first = rows.groupby("game_id").nth(0).set_index("game_id")
        second = rows.groupby("game_id").nth(1).set_index("game_id")
        out = pd.DataFrame({
            "home_team": first["team"], "away_team": second["team"],
            "home_proj": first["proj"], "away_proj": second["proj"],
            "actual_margin": first["points_for"] - second["points_for"],
            "actual_total": first["points_for"] + second["points_for"],
        })
        out["proj_margin"] = out["home_proj"] - out["away_proj"]
        out["proj_total"] = out["home_proj"] + out["away_proj"]
        return out.reset_index()


# make sure the listed home team always comes first (matters for neutral site games)
def orient_home(feats: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Make sure the listed home team's row sorts first, even at neutral sites."""
    home = games.set_index("game_id")["home_team"]
    feats = feats.copy()
    is_listed_home = feats["team"].values == home.reindex(feats["game_id"]).values
    # tiny tiebreaker that only matters when both rows have is_home = 0
    feats["is_home"] = feats["is_home"].astype(float) + np.where(is_listed_home, 1e-9, 0)
    return feats


# the fair test: predict each season using only the seasons before it
def walk_forward(feats: pd.DataFrame, feature_cols: list[str] = FEATURE_COLS,
                 verbose: bool = True) -> pd.DataFrame:
    """Out-of-sample predictions for every played game, plus live predictions for unplayed ones."""
    warmup = feats["season"].min()                       # ratings are still settling so dont train on it
    feats = feats[feats["season"] > warmup]
    seasons = sorted(feats["season"].unique())
    preds = []

    for season in seasons[MIN_TRAIN_SEASONS:]:
        train = feats[feats["season"] < season]
        test = feats[(feats["season"] == season) & feats["points_for"].notna()]
        if test.empty:
            continue
        preds.append(GameModel(feature_cols).fit(train).predict(test))
        if verbose:
            print(f"  backtest {season}: trained on {train['season'].min()}-{season - 1}, "
                  f"predicted {len(test) // 2} games")

    upcoming = feats[feats["points_for"].isna()]
    if not upcoming.empty:
        final = GameModel(feature_cols).fit(feats)
        preds.append(final.predict(upcoming))
        if verbose:
            print(f"  upcoming: trained on all {feats['points_for'].notna().sum() // 2} completed games, "
                  f"predicted {len(upcoming) // 2} unplayed games")
    return pd.concat(preds, ignore_index=True)


# save predictions to the database
def store(conn, preds: pd.DataFrame) -> None:
    placeholders = ", ".join(["%s"] * len(PRED_COLS))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in PRED_COLS if c != "game_id") + ", created_at = now()"
    sql = (f"INSERT INTO game_predictions ({', '.join(PRED_COLS)}) VALUES ({placeholders}) "
           f"ON CONFLICT (game_id) DO UPDATE SET {updates}")
    rows = [tuple(None if (isinstance(v, float) and math.isnan(v)) else
                  (v.item() if hasattr(v, "item") else v) for v in r)
            for r in preds[PRED_COLS].itertuples(index=False, name=None)]
    with conn.cursor() as cur:
        cur.executemany(sql, rows)


# ---------------------------------------------------------------------------
# grading: how good are the predictions and would betting them have made money
# ---------------------------------------------------------------------------
# finished games with predictions and betting lines, for grading
GRADE_SQL = """
SELECT g.game_id, g.season, g.week, g.home_team, g.away_team, g.home_score, g.away_score,
       g.spread_line, g.total_line, g.home_moneyline, g.away_moneyline,
       g.home_spread_odds, g.away_spread_odds, g.over_odds, g.under_odds,
       p.home_proj, p.away_proj, p.proj_margin, p.proj_total, p.home_win_prob,
       p.margin_sd, p.total_sd
FROM game_predictions p JOIN games g USING (game_id)
WHERE g.home_score IS NOT NULL
"""


# what vegas thought the home teams chances were
def market_home_prob(row) -> float:
    """The market's no-vig home win probability (from moneylines; spread as a fallback)."""
    if pd.notna(row.home_moneyline) and pd.notna(row.away_moneyline):
        return betting.no_vig_probs(row.home_moneyline, row.away_moneyline)[0]
    return betting.prob_margin_above(row.spread_line, 0, row.margin_sd)


# load finished games and figure out who won and by how much
def load_graded(conn) -> pd.DataFrame:
    df = fetch_df(conn, GRADE_SQL)
    num = [c for c in df.columns if c not in ("game_id", "home_team", "away_team")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["spread_line"])
    df["margin"] = df["home_score"] - df["away_score"]
    df["total"] = df["home_score"] + df["away_score"]
    df["home_won"] = (df["margin"] > 0).astype(float)
    df.loc[df["margin"] == 0, "home_won"] = 0.5
    df["market_home_prob"] = [market_home_prob(r) for r in df.itertuples()]
    return df


# report card: model vs market, season by season
def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    """Model vs market, per season and overall. Lower is better except pick accuracy."""
    def summarize(d):
        decided = d[d["home_won"] != 0.5]
        return pd.Series({
            "games": len(d),
            "model_margin_mae": (d["margin"] - d["proj_margin"]).abs().mean(),
            "market_margin_mae": (d["margin"] - d["spread_line"]).abs().mean(),
            "model_brier": ((d["home_win_prob"] - d["home_won"]) ** 2).mean(),
            "market_brier": ((d["market_home_prob"] - d["home_won"]) ** 2).mean(),
            "model_pick_acc": ((decided["home_win_prob"] > 0.5) == (decided["home_won"] == 1)).mean(),
            "market_pick_acc": ((decided["market_home_prob"] > 0.5) == (decided["home_won"] == 1)).mean(),
        })
    per_season = df.groupby("season").apply(summarize, include_groups=False)
    per_season.loc["all"] = summarize(df)
    return per_season


# when the model says 70%, does it actually happen about 70% of the time
def calibration_table(df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """When the model says 70%, does the home team win about 70% of the time?"""
    cut = pd.cut(df["home_win_prob"], np.linspace(0, 1, bins + 1))
    return (df.groupby(cut, observed=True)
              .agg(games=("home_won", "size"), predicted=("home_win_prob", "mean"),
                   actual=("home_won", "mean"))
              .reset_index(names="bucket"))


# profit or loss on a 1 unit bet at these odds
def _settle(won: pd.Series, odds: pd.Series) -> pd.Series:
    """Profit in units for 1-unit bets: win pays (decimal - 1), loss costs 1, push = 0 (NaN in `won`)."""
    dec = odds.fillna(betting.STANDARD_VIG_ODDS).map(betting.american_to_decimal)
    return np.where(won.isna(), 0.0, np.where(won == 1, dec - 1, -1.0))


# if you bet every time the model disagreed with vegas, would you have made money
def betting_backtest(df: pd.DataFrame) -> pd.DataFrame:
    """Flat 1-unit bets on every game where the model disagrees with the closing line enough.

    Three markets, each at a few edge thresholds:
      spread     bet the side the model favors vs the spread by >= N points
      total      bet over/under when the projected total differs by >= N points
      moneyline  bet a side when the model's EV at the closing price is >= N%
    Real closing prices are used when nflverse has them, -110 otherwise.
    Break-even at -110 is 52.4%.
    """
    out = []
    diff = df["proj_margin"] - df["spread_line"]
    cover = np.sign(df["margin"] - df["spread_line"])              # +1 home covered, -1 away covered, 0 push
    for n in (0, 1, 2, 3, 4):
        pick_home = diff >= n
        pick_away = diff <= -n if n > 0 else diff < 0
        for side, mask, odds_col, sign in (("home", pick_home, "home_spread_odds", 1),
                                           ("away", pick_away, "away_spread_odds", -1)):
            d = df[mask]
            c = cover[mask] * sign
            won = pd.Series(np.where(c == 0, np.nan, (c > 0).astype(float)), index=d.index)
            out.append({"market": "spread", "threshold": f">= {n} pts", "bets": len(d),
                        "wins": (won == 1).sum(), "losses": (won == 0).sum(),
                        "profit": _settle(won, d[odds_col]).sum()})

    tdiff = df["proj_total"] - df["total_line"]
    over_hit = np.sign(df["total"] - df["total_line"])
    for n in (0, 1, 2, 3, 4):
        for side, mask, odds_col, sign in (("over", tdiff >= max(n, 1e-9), "over_odds", 1),
                                           ("under", tdiff <= -max(n, 1e-9), "under_odds", -1)):
            d = df[mask]
            c = over_hit[mask] * sign
            won = pd.Series(np.where(c == 0, np.nan, (c > 0).astype(float)), index=d.index)
            out.append({"market": "total", "threshold": f">= {n} pts", "bets": len(d),
                        "wins": (won == 1).sum(), "losses": (won == 0).sum(),
                        "profit": _settle(won, d[odds_col]).sum()})

    ml = df.dropna(subset=["home_moneyline", "away_moneyline"])
    ev_home = [betting.expected_value(p, o) for p, o in zip(ml["home_win_prob"], ml["home_moneyline"])]
    ev_away = [betting.expected_value(1 - p, o) for p, o in zip(ml["home_win_prob"], ml["away_moneyline"])]
    ml = ml.assign(ev_home=ev_home, ev_away=ev_away)
    for n in (0.0, 0.03, 0.05, 0.10):
        for side, ev_col, odds_col, win_val in (("home", "ev_home", "home_moneyline", 1.0),
                                                ("away", "ev_away", "away_moneyline", 0.0)):
            d = ml[ml[ev_col] > n]
            won = pd.Series(np.where(d["home_won"] == 0.5, np.nan,
                                     (d["home_won"] == win_val).astype(float)), index=d.index)
            out.append({"market": "moneyline", "threshold": f"EV > {n:.0%}", "bets": len(d),
                        "wins": (won == 1).sum(), "losses": (won == 0).sum(),
                        "profit": _settle(won, d[odds_col]).sum()})

    res = (pd.DataFrame(out).groupby(["market", "threshold"], sort=False)
           [["bets", "wins", "losses", "profit"]].sum().reset_index())
    res["win_pct"] = res["wins"] / (res["wins"] + res["losses"])
    res["roi"] = res["profit"] / res["bets"]
    return res


# late news: mark guys out (or playing) for the upcoming week before the official report says so
def apply_overrides(conn, injuries: pd.DataFrame, outs, playing) -> pd.DataFrame:
    """outs / playing: strings like "DET:Jahmyr Gibbs" (team abbreviation, colon, player name).

    Only the next week with unplayed games is changed, and only for this run:
    nothing is written to injury_reports. A player who isn't on the report yet
    is added, found by name among players who have played for that team.
    """
    import board

    nxt = board.next_week(conn)
    if nxt is None:
        return injuries
    season, week = nxt
    injuries = injuries.copy()
    for spec, status in [(o, "Out") for o in outs] + [(p, None) for p in playing]:
        team, _, name = spec.partition(":")
        team, key = team.strip().upper(), normalize_name(name)
        if not key:
            raise SystemExit(f"Use TEAM:Player Name, e.g. DET:Jahmyr Gibbs (got {spec!r})")
        hit = ((injuries["season"] == season) & (injuries["week"] == week)
               & (injuries["team"] == team) & (injuries["player_name"] == key))
        if status is None:
            injuries = injuries[~hit]
        elif hit.any():
            injuries.loc[hit, "report_status"] = status
        else:
            found = fetch_df(conn, """
                SELECT p.player_id, p.display_name, p.position, MAX(g.gameday) AS last_game
                FROM players p JOIN player_game_stats s USING (player_id) JOIN games g USING (game_id)
                WHERE s.team = %s GROUP BY 1, 2, 3 ORDER BY last_game DESC""", (team,))
            found = found[found["display_name"].map(normalize_name) == key]
            if found.empty:
                raise SystemExit(f"Couldn't find {name.strip()} on {team}. Check the spelling and team.")
            r = found.iloc[0]
            injuries.loc[len(injuries)] = {"season": season, "week": week, "team": team,
                                           "player_name": key, "position": r["position"],
                                           "report_status": status, "gsis_id": r["player_id"]}
        print(f"  override: {team} {name.strip()} -> {status or 'playing'} (week {week})")
    return injuries


# did the new clues help? every model version on the exact same games
def compare_versions(conn, older: dict[str, pd.DataFrame]) -> None:
    """older: {"label": predictions from walk_forward()} for earlier feature sets."""
    current = load_graded(conn)
    if current.empty:
        return
    pred_cols = ["home_proj", "away_proj", "proj_margin", "proj_total", "home_win_prob",
                 "margin_sd", "total_sd"]
    base = current.drop(columns=pred_cols)
    versions = {label: base.merge(p[["game_id"] + pred_cols], on="game_id") for label, p in older.items()}
    versions["v3 (+ injuries weighted by production)"] = current
    common = set.intersection(*(set(d["game_id"]) for d in versions.values()))
    rows = []
    for name, d in versions.items():
        d = d[d["game_id"].isin(common)]
        acc = accuracy_table(d).loc["all"]
        bets = betting_backtest(d)
        spread = bets[bets["market"] == "spread"].set_index("threshold")
        rows.append({"model": name, "margin_mae": acc["model_margin_mae"], "brier": acc["model_brier"],
                     "pick_acc": acc["model_pick_acc"],
                     "ats_all_win%": spread.loc[">= 0 pts", "win_pct"],
                     "ats_3+_win%": spread.loc[">= 3 pts", "win_pct"],
                     "ats_3+_bets": spread.loc[">= 3 pts", "bets"]})
    rows.append({"model": "market (closing line)", "margin_mae": acc["market_margin_mae"],
                 "brier": acc["market_brier"], "pick_acc": acc["market_pick_acc"]})
    pd.set_option("display.width", 160)
    print("\nMODEL VERSIONS (same out-of-sample games)")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# print the full report card
def report(conn) -> None:
    df = load_graded(conn)
    if df.empty:
        print("No graded predictions yet. Run `python model.py` first.")
        return
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print(f"\nGraded {len(df)} out-of-sample games, seasons {df.season.min()}-{df.season.max()}\n")
    print("MODEL vs MARKET (lower MAE/Brier = better)")
    print(accuracy_table(df).to_string(), "\n")
    print("CALIBRATION (home win probability)")
    print(calibration_table(df).to_string(index=False), "\n")
    print("BETTING BACKTEST (flat 1-unit bets at closing prices; ROI = profit per unit risked)")
    print(betting_backtest(df).to_string(index=False))


# runs everything: test, save, report
def main() -> int:
    parser = argparse.ArgumentParser(description="Train, backtest and store NFL game predictions.")
    parser.add_argument("--dsn", default=DEFAULT_DSN)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--out", action="append", default=[], metavar="TEAM:Player",
                        help='late news: treat a player as out this week, e.g. --out "DET:Jahmyr Gibbs"')
    parser.add_argument("--playing", action="append", default=[], metavar="TEAM:Player",
                        help="late news: a player on the injury report will play after all")
    args = parser.parse_args()

    with psycopg.connect(args.dsn) as conn:
        if not args.report_only:
            games, offense, qb_games, missing = load_inputs(conn, args.out, args.playing)
            feats = orient_home(build_features(games, offense, qb_games, missing), games)
            print("Walk-forward backtest:")
            preds = walk_forward(feats)
            store(conn, preds)
            conn.commit()
            print(f"Stored {len(preds)} predictions in game_predictions.")
            # same fair test with the older feature sets, to show what each upgrade added
            compare_versions(conn, {
                "v1 (team ratings + QB)": walk_forward(feats, FEATURE_COLS_V1, verbose=False),
                "v2 (+ matchups, injuries by snaps, weather)": walk_forward(feats, FEATURE_COLS_V2,
                                                                            verbose=False),
            })
        report(conn)
    return 0


if __name__ == "__main__":
    sys.exit(main())

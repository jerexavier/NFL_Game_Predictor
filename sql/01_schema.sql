-- builds the databases tables (kinda like sheets in a spreadsheet),
-- the rules that block bad data, and saved questions (views)
-- NFL stats database schema (PostgreSQL)
--
-- Four tables in a classic star-ish layout:
--
--   teams, players, games   = "dimension" tables: one row per thing, each with a natural key
--   player_game_stats       = the "fact" table: one row per player per game, pointing at all three
--
-- Design decisions worth knowing:
--   * Natural keys (team abbreviation, nflverse player id, nflverse game id) are used as
--     primary keys instead of auto-increment integers, because the source data already
--     has stable unique ids and it makes upserts and ad-hoc queries much easier to read.
--   * Season/week/game type are stored ONCE on `games`, not repeated on every stats row.
--     That is normalization: one fact lives in one place, so it can't disagree with itself.
--   * CHECK constraints make impossible data (completions > attempts, a negative score)
--     fail loudly at load time instead of quietly poisoning every query later.
--
-- Safe to run repeatedly: tables/indexes are IF NOT EXISTS, views are dropped and recreated.
-- (CHECK constraints are only applied when a table is first created.)

-- One row per franchise. nflverse includes old abbreviations (OAK, SD, STL) as
-- separate rows, which is why there are 36 teams rather than 32.
-- table: one row per team
CREATE TABLE IF NOT EXISTS teams (
    team_abbr     TEXT PRIMARY KEY,
    team_name     TEXT NOT NULL,
    team_nick     TEXT,
    team_conf     TEXT,
    team_division TEXT
);

-- One row per player. Derived from the stats data by ingest.py (there is no
-- standalone player dataset), so it only contains players who have a stat line.
-- table: one row per player
CREATE TABLE IF NOT EXISTS players (
    player_id    TEXT PRIMARY KEY,          -- nflverse / GSIS id
    display_name TEXT NOT NULL,
    position     TEXT                       -- most recent position seen in the loaded data
);

-- One row per game: schedule, final score, venue conditions, and the closing
-- betting lines. home_team/away_team are foreign keys to teams, so a game can't
-- reference a team that doesn't exist.
-- table: one row per game (teams, score, weather, betting lines)
CREATE TABLE IF NOT EXISTS games (
    game_id    TEXT PRIMARY KEY,            -- e.g. 2023_01_DET_KC
    season     SMALLINT NOT NULL,
    game_type  TEXT NOT NULL CHECK (game_type IN ('REG', 'WC', 'DIV', 'CON', 'SB')),
    week       SMALLINT NOT NULL CHECK (week BETWEEN 1 AND 22),
    gameday    DATE NOT NULL,
    home_team  TEXT NOT NULL REFERENCES teams (team_abbr),
    away_team  TEXT NOT NULL REFERENCES teams (team_abbr),
    home_score SMALLINT CHECK (home_score >= 0),   -- NULL for games not yet played
    away_score SMALLINT CHECK (away_score >= 0),
    overtime   BOOLEAN NOT NULL DEFAULT FALSE,
    roof       TEXT,
    surface    TEXT,
    temp       SMALLINT,
    wind       SMALLINT,
    spread_line DOUBLE PRECISION,           -- positive = HOME team favored by this many points
    total_line  DOUBLE PRECISION,           -- the over/under
    stadium    TEXT
);

-- One row per player per game. Season/week/game type live on `games`;
-- join to it when you need them.
--
-- The composite primary key (player_id, game_id) is what the ingest script's
-- ON CONFLICT clause targets: re-loading the same game updates the row in place.
-- Columns are nullable because a QB has no receiving stats and a WR no passing
-- stats; NULL means "not applicable", which aggregates like SUM() ignore.
-- table: one row per player per game (their stat line)
CREATE TABLE IF NOT EXISTS player_game_stats (
    player_id     TEXT NOT NULL REFERENCES players (player_id),
    game_id       TEXT NOT NULL REFERENCES games (game_id),
    team          TEXT NOT NULL REFERENCES teams (team_abbr),
    opponent_team TEXT REFERENCES teams (team_abbr),
    position      TEXT,                     -- position in this game

    -- passing
    completions           INTEGER,
    attempts              INTEGER,
    passing_yards         INTEGER,
    passing_tds           INTEGER,
    passing_interceptions INTEGER,
    sacks_suffered        INTEGER,
    passing_epa           DOUBLE PRECISION,
    passing_cpoe          DOUBLE PRECISION,

    -- rushing
    carries       INTEGER,
    rushing_yards INTEGER,
    rushing_tds   INTEGER,
    rushing_epa   DOUBLE PRECISION,

    -- receiving
    receptions      INTEGER,
    targets         INTEGER,
    receiving_yards INTEGER,
    receiving_tds   INTEGER,
    receiving_epa   DOUBLE PRECISION,

    fantasy_points_ppr DOUBLE PRECISION,

    PRIMARY KEY (player_id, game_id),
    -- Sanity checks. The "IS NULL OR" parts let rows with no passing/receiving
    -- data through; the comparison only applies when both numbers are present.
    CHECK (completions IS NULL OR attempts IS NULL OR completions <= attempts),
    CHECK (receptions  IS NULL OR targets  IS NULL OR receptions  <= targets)
);

-- Columns added for the prediction model (v0.2). CREATE TABLE IF NOT EXISTS
-- won't add columns to a table that already exists, so they are added here with
-- ADD COLUMN IF NOT EXISTS. That keeps an older database upgradable by simply
-- re-running ingest.py.
-- extra game columns for the model: rest days, odds, starting QBs
ALTER TABLE games ADD COLUMN IF NOT EXISTS location         TEXT;              -- 'Home' or 'Neutral'
ALTER TABLE games ADD COLUMN IF NOT EXISTS home_rest        SMALLINT;          -- days since last game
ALTER TABLE games ADD COLUMN IF NOT EXISTS away_rest        SMALLINT;
ALTER TABLE games ADD COLUMN IF NOT EXISTS div_game         BOOLEAN;
ALTER TABLE games ADD COLUMN IF NOT EXISTS home_moneyline   INTEGER;           -- American odds, e.g. -150 / +130
ALTER TABLE games ADD COLUMN IF NOT EXISTS away_moneyline   INTEGER;
ALTER TABLE games ADD COLUMN IF NOT EXISTS home_spread_odds INTEGER;           -- price of each side of the spread, usually -110
ALTER TABLE games ADD COLUMN IF NOT EXISTS away_spread_odds INTEGER;
ALTER TABLE games ADD COLUMN IF NOT EXISTS over_odds        INTEGER;
ALTER TABLE games ADD COLUMN IF NOT EXISTS under_odds       INTEGER;
ALTER TABLE games ADD COLUMN IF NOT EXISTS home_qb_id       TEXT;              -- starting QB (projected, for future games)
ALTER TABLE games ADD COLUMN IF NOT EXISTS away_qb_id       TEXT;
ALTER TABLE games ADD COLUMN IF NOT EXISTS home_qb_name     TEXT;
ALTER TABLE games ADD COLUMN IF NOT EXISTS away_qb_name     TEXT;

-- table: one row per player on each weeks injury report
-- report_status is the game-day designation: Out, Doubtful or Questionable.
-- Players are matched to snap counts by team + cleaned-up name (see ingest.py).
CREATE TABLE IF NOT EXISTS injury_reports (
    season        SMALLINT NOT NULL,
    game_type     TEXT     NOT NULL,
    week          SMALLINT NOT NULL,
    team          TEXT     NOT NULL,
    player_name   TEXT     NOT NULL,
    position      TEXT,
    report_status TEXT,
    PRIMARY KEY (season, game_type, week, team, player_name)
);
ALTER TABLE injury_reports ADD COLUMN IF NOT EXISTS gsis_id TEXT;   -- links to players.player_id

-- table: how much of each game every player was on the field for (0 to 1)
-- A starter is usually near 1.0; it measures how much a missing player matters.
CREATE TABLE IF NOT EXISTS snap_counts (
    game_id       TEXT NOT NULL REFERENCES games (game_id),
    pfr_player_id TEXT NOT NULL,
    season        SMALLINT NOT NULL,
    week          SMALLINT NOT NULL,
    team          TEXT NOT NULL,
    player_name   TEXT NOT NULL,
    position      TEXT,
    offense_pct   DOUBLE PRECISION CHECK (offense_pct BETWEEN 0 AND 1),
    defense_pct   DOUBLE PRECISION CHECK (defense_pct BETWEEN 0 AND 1),
    PRIMARY KEY (game_id, pfr_player_id)
);

-- Model output: one row per game, written by model.py.
-- For past games these are OUT-OF-SAMPLE predictions from a walk-forward
-- backtest (the model that produced them never saw that season), so they can be
-- graded honestly. For unplayed games they come from the model trained on every
-- completed game. Re-running model.py overwrites the rows (upsert on game_id).
-- table: the models prediction for each game
CREATE TABLE IF NOT EXISTS game_predictions (
    game_id        TEXT PRIMARY KEY REFERENCES games (game_id),
    model_version  TEXT NOT NULL,
    trained_through DATE NOT NULL,            -- last game date the model was fit on
    home_proj      DOUBLE PRECISION NOT NULL, -- projected points
    away_proj      DOUBLE PRECISION NOT NULL,
    proj_margin    DOUBLE PRECISION NOT NULL, -- home minus away
    proj_total     DOUBLE PRECISION NOT NULL,
    home_win_prob  DOUBLE PRECISION NOT NULL CHECK (home_win_prob BETWEEN 0 AND 1),
    margin_sd      DOUBLE PRECISION NOT NULL, -- spread of outcomes around proj_margin
    total_sd       DOUBLE PRECISION NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Indexes for the common access patterns (filter by game, team, position).
-- Primary keys are indexed automatically; these cover the OTHER columns queries
-- filter or join on. Without them, "WHERE position = 'QB'" scans all 93K rows.
-- The last one is an expression index: it matches `WHERE lower(display_name) LIKE ...`
-- in the API's player search exactly, so that search doesn't scan the table.
-- indexes: like the index in a book, they make the common lookups fast
CREATE INDEX IF NOT EXISTS idx_games_season_week   ON games (season, week);
CREATE INDEX IF NOT EXISTS idx_stats_game          ON player_game_stats (game_id);
CREATE INDEX IF NOT EXISTS idx_stats_team          ON player_game_stats (team);
CREATE INDEX IF NOT EXISTS idx_stats_position      ON player_game_stats (position);
CREATE INDEX IF NOT EXISTS idx_players_name        ON players (lower(display_name));

-- Views: reusable building blocks for the API and the analysis queries.
-- Dropped and recreated each run (CREATE OR REPLACE can't change a view's columns).
DROP VIEW IF EXISTS qb_season_totals;
DROP VIEW IF EXISTS team_games;
DROP VIEW IF EXISTS team_game_offense;

-- One row per QB per regular season, with the rate stats pre-computed.
-- A view is a saved SELECT that can be queried like a table. It stores no data;
-- Postgres re-runs the query each time, so it is always in sync with the tables.
-- NULLIF(x, 0) turns a zero denominator into NULL so division never errors.
-- saved question: each QBs season totals
CREATE OR REPLACE VIEW qb_season_totals AS
SELECT p.player_id,
       p.display_name,
       g.season,
       COUNT(*)                                                     AS games,
       SUM(s.attempts)                                              AS attempts,
       SUM(s.completions)                                           AS completions,
       SUM(s.passing_yards)                                         AS passing_yards,
       SUM(s.passing_tds)                                           AS passing_tds,
       SUM(s.passing_interceptions)                                 AS interceptions,
       SUM(s.passing_epa)                                           AS passing_epa,
       SUM(s.passing_epa) / NULLIF(SUM(s.attempts), 0)              AS epa_per_attempt,
       SUM(s.completions)::numeric / NULLIF(SUM(s.attempts), 0)     AS completion_pct
FROM player_game_stats s
JOIN players p USING (player_id)
JOIN games   g USING (game_id)
WHERE g.game_type = 'REG' AND s.position = 'QB'
GROUP BY p.player_id, p.display_name, g.season;

-- Every regular-season game seen from each team's side (one game -> two rows).
-- Makes team-level questions (records, margins, spread results) a plain GROUP BY.
--
-- Why: `games` has home_team and away_team as two columns, so "all of KC's games"
-- needs `WHERE home_team = 'KC' OR away_team = 'KC'` and then a CASE to work out
-- which score was theirs. UNION ALL-ing the home view and the away view once,
-- here, means every downstream query just says `WHERE team = 'KC'`.
-- (UNION ALL, not UNION: UNION would also de-duplicate, which is slower and
-- unnecessary since the two halves can't overlap.)
-- saved question: every game from each teams point of view
CREATE OR REPLACE VIEW team_games AS
SELECT game_id, season, week, home_team AS team, away_team AS opponent, TRUE  AS is_home,
       home_score AS points_for, away_score AS points_against,
       -- nflverse spread_line is positive when the HOME team is favored,
       -- so from each team's side: positive = favored by that many points.
       spread_line AS favored_by, total_line
FROM games WHERE game_type = 'REG'
UNION ALL
SELECT game_id, season, week, away_team,         home_team,           FALSE,
       away_score,               home_score,
       -spread_line,             total_line
FROM games WHERE game_type = 'REG';


-- One row per team per game: that team's offensive production, summed from its
-- players' stat lines. This is what the prediction model learns from.
--
-- Offensive EPA = passing EPA + rushing EPA. Receiving EPA is left out on
-- purpose: it is the same plays as passing EPA seen from the receiver's side, so
-- adding it would count every completion twice.
-- plays = pass attempts + sacks + carries, so off_epa / plays is EPA per play,
-- a pace-free efficiency number. A team's *defense* is just its opponents'
-- offense, so no separate defensive view is needed.
-- saved question: each teams offense per game, split into passing and running
CREATE OR REPLACE VIEW team_game_offense AS
SELECT s.game_id,
       s.team,
       SUM(COALESCE(s.passing_epa, 0) + COALESCE(s.rushing_epa, 0))               AS off_epa,
       SUM(COALESCE(s.attempts, 0) + COALESCE(s.sacks_suffered, 0)
           + COALESCE(s.carries, 0))                                               AS plays,
       SUM(COALESCE(s.passing_epa, 0))                                             AS pass_epa,
       SUM(COALESCE(s.attempts, 0) + COALESCE(s.sacks_suffered, 0))                AS dropbacks,
       SUM(COALESCE(s.rushing_epa, 0))                                             AS rush_epa,
       SUM(COALESCE(s.carries, 0))                                                 AS carries,
       SUM(COALESCE(s.sacks_suffered, 0))                                          AS sacks
FROM player_game_stats s
GROUP BY s.game_id, s.team;

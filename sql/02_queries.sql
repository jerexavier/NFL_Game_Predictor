-- 11 example questions for the database, each one explains its answer
-- Analysis queries. Run them with:
--   psql "$DATABASE_URL" -f sql/02_queries.sql
-- or paste one at a time into any SQL client / BI tool.
-- Tweak the season and thresholds, and add your own.
--
-- Techniques used, roughly in order of appearance:
--   views, GROUP BY / HAVING, CTEs (WITH ...), window functions (AVG OVER, LAG,
--   RANK, SUM OVER PARTITION BY), CASE, COALESCE, NULLIF, boolean-to-int counting,
--   STDDEV_SAMP. Each query's comment says what it is for and what the
--   non-obvious part does.
--
-- Recurring patterns:
--   * JOIN ... USING (col) is shorthand for ON a.col = b.col when the names match.
--   * g.game_type = 'REG' filters out the playoffs so season totals are comparable.
--   * s.attempts >= 10 (or similar) keeps garbage-time and injury cameos out of averages.
--   * ROUND(x::numeric, n): Postgres only rounds NUMERIC to n places, so DOUBLE
--     PRECISION values (the EPA columns) are cast first.


-- 1. Most efficient QBs of a season: EPA per pass attempt (min 300 attempts)
--    (qb_season_totals is a view defined in 01_schema.sql; the raw join is in query 2)
SELECT display_name, attempts, passing_yards,
       ROUND(epa_per_attempt::numeric, 3)   AS epa_per_attempt,
       ROUND(100 * completion_pct, 1)       AS completion_pct
FROM qb_season_totals
WHERE season = 2023 AND attempts >= 300
ORDER BY epa_per_attempt DESC
LIMIT 15;


-- 2. Rolling 4-game average of passing yards for one QB (window function)
--    AVG(...) OVER (...) computes an average *per row* instead of collapsing the
--    rows like GROUP BY would. PARTITION BY player_id restarts the calculation for
--    each QB; ORDER BY week puts games in order; ROWS BETWEEN 3 PRECEDING AND
--    CURRENT ROW is the sliding 4-game window. (It is 4 *games*, not 4 weeks, so a
--    bye week doesn't leave a hole.)
WITH qb_games AS (
    SELECT p.player_id, p.display_name, g.season, g.week, s.passing_yards
    FROM player_game_stats s
    JOIN players p USING (player_id)
    JOIN games   g USING (game_id)
    WHERE g.season = 2023
      AND g.game_type = 'REG'
      AND s.position = 'QB'
      AND s.attempts >= 10
)
SELECT display_name, week, passing_yards,
       ROUND(AVG(passing_yards) OVER (
           PARTITION BY player_id
           ORDER BY week
           ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
       ), 1) AS rolling_4_game_avg
FROM qb_games
WHERE display_name = 'Patrick Mahomes'   -- change me
ORDER BY week;


-- 3. Season-over-season change in passing yards (LAG)
--    LAG(col) OVER (PARTITION BY player ORDER BY season) returns the value from the
--    player's *previous* row, i.e. last season. It is NULL for a player's first
--    season in the data (or if the prior season fell below the HAVING threshold),
--    which is why some rows have an empty change_vs_prior.
WITH season_totals AS (
    SELECT p.player_id, p.display_name, g.season, SUM(s.passing_yards) AS passing_yards
    FROM player_game_stats s
    JOIN players p USING (player_id)
    JOIN games   g USING (game_id)
    WHERE g.game_type = 'REG' AND s.position = 'QB'
    GROUP BY p.player_id, p.display_name, g.season
    HAVING SUM(s.attempts) >= 200
)
SELECT display_name, season, passing_yards,
       LAG(season)        OVER (PARTITION BY player_id ORDER BY season) AS prior_season,
       passing_yards - LAG(passing_yards) OVER (PARTITION BY player_id ORDER BY season) AS change_vs_prior
FROM season_totals
ORDER BY season DESC, passing_yards DESC
LIMIT 20;


-- 4. Top 5 passers in each season (RANK inside a CTE)
--    You can't put a window function in WHERE, so the rank is computed in a CTE
--    and filtered in the outer query. RANK (vs ROW_NUMBER) gives ties the same
--    number, so a season can occasionally show more than 5 rows.
WITH season_totals AS (
    SELECT p.display_name, g.season, SUM(s.passing_yards) AS passing_yards
    FROM player_game_stats s
    JOIN players p USING (player_id)
    JOIN games   g USING (game_id)
    WHERE g.game_type = 'REG' AND s.position = 'QB'
    GROUP BY p.player_id, p.display_name, g.season
),
ranked AS (
    SELECT *, RANK() OVER (PARTITION BY season ORDER BY passing_yards DESC) AS yards_rank
    FROM season_totals
)
SELECT season, yards_rank, display_name, passing_yards
FROM ranked
WHERE yards_rank <= 5
ORDER BY season, yards_rank;


-- 5. Do QBs throw for more yards at home or on the road?
--    The CASE compares the player's team to the game's home_team to label the row.
--    Grouping by the alias `venue` works in Postgres because it is defined in SELECT.
--    (Finding: more yards at home, but slightly LOWER EPA.)
SELECT CASE WHEN s.team = g.home_team THEN 'home' ELSE 'away' END AS venue,
       COUNT(*)                                        AS qb_games,
       ROUND(AVG(s.passing_yards), 1)                  AS avg_passing_yards,
       ROUND(AVG(s.passing_epa)::numeric, 2)           AS avg_epa
FROM player_game_stats s
JOIN games g USING (game_id)
WHERE g.game_type = 'REG'
  AND s.position = 'QB'
  AND s.attempts >= 10
GROUP BY venue;


-- 6. Turf vs. grass: does the playing surface change passing production?
--    nflverse stores the surface *brand* (fieldturf, matrixturf, sportturf,
--    astroturf, a_turf), so a CASE collapses everything that isn't grass into
--    one "turf" bucket. Blank/NULL surfaces get their own "unknown" row so they
--    don't silently pollute either group.
SELECT CASE
           WHEN g.surface = 'grass'                  THEN 'grass'
           WHEN g.surface IS NULL OR g.surface = ''  THEN 'unknown'
           ELSE 'turf'
       END                                           AS surface,
       COUNT(*)                                      AS qb_games,
       ROUND(AVG(s.passing_yards), 1)                AS avg_passing_yards,
       ROUND(AVG(s.passing_epa)::numeric, 2)         AS avg_epa,
       ROUND(AVG(s.sacks_suffered), 2)               AS avg_sacks
FROM player_game_stats s
JOIN games g USING (game_id)
WHERE g.game_type = 'REG'
  AND s.position = 'QB'
  AND s.attempts >= 10
GROUP BY 1
ORDER BY avg_passing_yards DESC;

-- 7. Team records and scoring margin per season (uses the team_games view,
--    which turns each game into two rows so every team can be grouped directly)
--    (points_for > points_against)::int is TRUE/FALSE cast to 1/0, so SUM() of it
--    is a count of wins. Cheaper to read than SUM(CASE WHEN ... THEN 1 ELSE 0 END).
SELECT season, team,
       SUM((points_for > points_against)::int)    AS wins,
       SUM((points_for < points_against)::int)    AS losses,
       SUM((points_for = points_against)::int)    AS ties,
       ROUND(AVG(points_for), 1)                  AS avg_points_for,
       ROUND(AVG(points_against), 1)              AS avg_points_against,
       ROUND(AVG(points_for - points_against), 1) AS avg_margin
FROM team_games
WHERE points_for IS NOT NULL
GROUP BY season, team
ORDER BY season DESC, avg_margin DESC;


-- 8. Does the betting market know? How often the favorite wins and covers, by season.
--    `favored_by` is from the team's point of view (positive = this team was favored).
SELECT season,
       COUNT(*)                                                                  AS favorite_games,
       ROUND(100.0 * AVG((points_for > points_against)::int), 1)                 AS pct_favorite_won,
       ROUND(100.0 * AVG(((points_for - points_against) > favored_by)::int), 1)  AS pct_favorite_covered,
       ROUND(100.0 * AVG(((points_for - points_against) = favored_by)::int), 1)  AS pct_push,
       ROUND(AVG(favored_by)::numeric, 1)                                               AS avg_spread,
       ROUND(AVG(points_for - points_against), 1)                                AS avg_actual_margin
FROM team_games
WHERE favored_by > 0 AND points_for IS NOT NULL
GROUP BY season
ORDER BY season;


-- 9. Target share leaders: a receiver's share of his team's targets in a season.
--    Two window functions over different partitions, no self-join needed:
--      SUM(targets) OVER (PARTITION BY team, season) = the team's total targets, on every row
--      RANK() OVER (ORDER BY targets DESC)           = league-wide rank by raw targets
--    Dividing a row's targets by the first gives that player's share. The classic
--    way to do this is a subquery of team totals joined back in; a window does it in one pass.
WITH season_targets AS (
    SELECT p.display_name, s.position, s.team, g.season,
           SUM(s.targets)         AS targets,
           SUM(s.receiving_yards) AS receiving_yards,
           SUM(s.receptions)      AS receptions
    FROM player_game_stats s
    JOIN players p USING (player_id)
    JOIN games   g USING (game_id)
    WHERE g.season = 2023 AND g.game_type = 'REG' AND s.targets > 0
    GROUP BY p.player_id, p.display_name, s.position, s.team, g.season
)
SELECT display_name, position, team, targets, receptions, receiving_yards,
       ROUND(100.0 * targets / SUM(targets) OVER (PARTITION BY team, season), 1) AS team_target_share_pct,
       RANK() OVER (ORDER BY targets DESC)                                        AS target_rank
FROM season_targets
ORDER BY team_target_share_pct DESC
LIMIT 15;


-- 10. Consistency vs. volume: which QBs have the steadiest week-to-week output?
--     Low standard deviation relative to the mean = reliable; high = boom-or-bust.
--     The coefficient of variation (stddev / mean) is used rather than raw stddev
--     so a 270-yard-per-game QB and a 190-yard-per-game QB are compared fairly.
--     STDDEV_SAMP is the sample standard deviation (divides by n-1), the right
--     choice when the games are treated as a sample of the QB's ability.
SELECT p.display_name,
       COUNT(*)                                    AS games,
       ROUND(AVG(s.passing_yards), 1)              AS avg_yards,
       ROUND(STDDEV_SAMP(s.passing_yards), 1)      AS stddev_yards,
       ROUND(STDDEV_SAMP(s.passing_yards) / NULLIF(AVG(s.passing_yards), 0), 2) AS coef_of_variation,
       MIN(s.passing_yards)                        AS worst_game,
       MAX(s.passing_yards)                        AS best_game
FROM player_game_stats s
JOIN players p USING (player_id)
JOIN games   g USING (game_id)
WHERE g.season = 2023 AND g.game_type = 'REG' AND s.position = 'QB' AND s.attempts >= 10
GROUP BY p.player_id, p.display_name
HAVING COUNT(*) >= 12
ORDER BY coef_of_variation;


-- 11. Model vs market: whose projected margin was closer to the real one? (needs `python model.py`)
--     game_predictions holds out-of-sample predictions, so this is a fair fight.
--     ABS() of the error, averaged, is the mean absolute error (MAE): the typical
--     number of points each side missed by. The FILTER clause counts only the
--     games where the model's line beat the market's.
SELECT g.season,
       COUNT(*)                                                                    AS games,
       ROUND(AVG(ABS((g.home_score - g.away_score) - p.proj_margin))::numeric, 2)  AS model_mae,
       ROUND(AVG(ABS((g.home_score - g.away_score) - g.spread_line))::numeric, 2)  AS market_mae,
       ROUND(100.0 * COUNT(*) FILTER (
           WHERE ABS((g.home_score - g.away_score) - p.proj_margin)
               < ABS((g.home_score - g.away_score) - g.spread_line)) / COUNT(*), 1) AS pct_model_closer
FROM game_predictions p
JOIN games g USING (game_id)
WHERE g.home_score IS NOT NULL AND g.spread_line IS NOT NULL
GROUP BY g.season
ORDER BY g.season;

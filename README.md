# NFL Stats Database and Game Model

I built a Postgres database of every NFL game and player stat line since 2015, a Python script that loads it, a bunch of SQL queries to dig through it, and a REST API to serve it. On top of that there's a model that predicts scores and win chances for every game, checks itself against the Vegas lines, and runs a Streamlit dashboard I use to price bets.

**The short version:** I tested it on 2,434 games it never saw (2018 to 2026). It picks 65.6% of winners and misses the final margin by 10.06 points on average. Vegas closing lines still do better on both (66.5% and 9.79 points), and betting every time my model disagreed with Vegas would've lost money at most thresholds. So it's a solid estimate of a game, but it's not a proven way to beat the sportsbooks, and I'd rather show that than hide it.

All the data comes from [nflverse](https://github.com/nflverse) through the `nflreadpy` package. Check nflverse for attribution and licensing.

## What's in here

| File | What it does |
| --- | --- |
| `sql/01_schema.sql` | Tables, keys, foreign keys, CHECK constraints, indexes and 3 views (`qb_season_totals`, `team_games`, `team_game_offense`) |
| `ingest.py` | Downloads the nflverse data and upserts it into Postgres. Safe to rerun |
| `sql/02_queries.sql` | 11 analysis queries: joins, CTEs, views, window functions (`RANK`, `LAG`, rolling averages, partitioned shares), `STDDEV` |
| `features.py` | Builds the clues for each game (team ratings, Elo, QB ratings, matchups, injuries, weather) in date order so nothing from the future leaks in |
| `model.py` | Trains the score model, runs the backtest, saves predictions, prints the report card |
| `betting.py` | Odds conversion, taking out the sportsbook's cut, expected value, Kelly bet sizing |
| `board.py` | Puts predictions next to the betting lines and works out the edges (the API and dashboard both use it) |
| `dashboard.py` | Streamlit app: this week's predictions, a bet calculator, and the model's track record |
| `api.py` | FastAPI app: stats endpoints plus predictions, bet pricing and backtest results |
| `tests/` | Unit tests for the loader, features (including a data leakage test) and betting math, plus API tests against the real database |
| `.github/workflows/ci.yml` | GitHub Actions: spins up Postgres, loads 4 seasons, trains the model, runs every query and every test |
| `docker-compose.yml` | Local Postgres 16 |

Loading the default range (2015-2026) gives you 3,300 games, 6,211 players, 213,073 player-game rows, 33,854 injury report entries and 295,061 snap count rows. Takes about 30 seconds.

## Schema

```
teams (team_abbr PK)
  ^
  |--- games (game_id PK; home_team, away_team -> teams)
  |        ^
  |        |
players (player_id PK)      player_game_stats (PK: player_id, game_id;
  ^                           team, opponent_team -> teams)
  |_________________________/
```

`player_game_stats` has one row per player per game. Season, week and game type live on `games`, so most queries join the two.

`games` also has each game's closing moneylines, spread and total prices, rest days, and the listed starting QBs (nflverse lists projected starters for upcoming games too). `game_predictions` holds one model prediction per game.

There are 3 views on top of the tables:

- `qb_season_totals` - one row per QB per regular season with rate stats (EPA per attempt, completion %) already calculated. The `/leaders/passing` endpoint and query 1 use it.
- `team_games` - every game from each team's side (one game turns into two rows), with the betting line flipped to that team's view. Makes records, margins and against-the-spread questions a simple `GROUP BY`.
- `team_game_offense` - each team's offensive EPA per game, split into passing (EPA, dropbacks, sacks) and running (EPA, carries), added up from the players' stat lines. The model's efficiency and matchup ratings come from this.

Two more tables feed the injury part of the model: `injury_reports` (each week's Out/Doubtful/Questionable list) and `snap_counts` (how much of each game every player was on the field for).

## Stuff I found (2020-2024 regular seasons)

These come straight from `sql/02_queries.sql` on the default load.

- **Home QBs throw for more yards but are actually *less* valuable.** They average 230.8 passing yards at home vs 224.9 on the road, but their passing EPA is lower (1.14 vs 1.23). Yards and efficiency aren't the same thing. (query 5)
- **Domes are worth about 20 yards a game.** QBs average 242.4 passing yards in domes, 236.1 under a closed retractable roof and 221.9 outdoors. (query 6)
- **Favorites win, but they don't cover.** Favorites won 62-71% of games each season but only covered 44-53% of the time. The average line (~5 points) lines up with the average actual margin (~5 points) really closely. (query 8)
- **Target share tops out around 30%.** In 2023 the most targeted receivers (Davante Adams 33.0%, Tyreek Hill 31.1%, A.J. Brown 30.1%) got about a third of their team's targets. (query 9)
- **Volume and consistency are different skills.** Among 2023 QBs, Jordan Love and Jared Goff were the most consistent week to week (coefficient of variation 0.19), while C.J. Stroud had a top 5 average (273.9) with one of the widest ranges (91 to 470 yards). (query 10)

## The prediction model

### How it works

1. **Clues built without peeking** (`features.py`). It goes through the games in kickoff order. For each game it writes down both teams' current ratings first, and only after that does it update them with the result. So a game's own score can never sneak into its own prediction, and `tests/test_features.py` proves it by changing a result and checking that game's clues stay the same while the next game's change.

   What it tracks for each team: points scored and allowed, offensive and defensive EPA per play (weighted toward recent games, about an 8 game memory), and an Elo rating that moves more for bigger wins. Every rating gets pulled 40% back toward average at the start of each season since rosters change. Each starting QB gets his own rating too: EPA per dropback, weighted toward recent games and assumed to be backup level until he's played enough.

   In version 2 I added the stuff you'd actually look at before betting:
   - **Run and pass matchups.** Separate ratings for each team's run game and pass game on both sides of the ball. A run-heavy team going against a defense that gives up a lot on the ground gets a higher rush matchup, and a good QB going against a bad pass defense gets a higher QB vs pass defense score.
   - **Pass protection vs pass rush.** Sacks allowed per dropback against the other team's sacks per dropback.
   - **Injuries.** For every player listed Out, Doubtful or Questionable, how much he usually plays (last 8 games before this week) times how likely he is to sit (1.0 / 0.8 / 0.25), added up for the offense and the defense. Missing two full-time offensive starters is about 2.0. QBs are handled by the QB rating instead.
   - **Weather.** Wind speed and a cold game flag for outdoor games, plus a dome flag. nflverse only fills in weather after a game is played, so it helps the model learn from old games but it's blank for upcoming ones.

   Version 3 fixed the biggest weakness with injuries:
   - **Injuries weighted by production.** Snap counts treat a star like any other starter, so the model also adds up each missing player's usual share of his team's yards from scrimmage (rushing + receiving, last 8 games) times the same status weight. A running back with 39% of his offense's yards counts as 0.39, a blocking tight end counts as about zero.
   - **Late news overrides.** The official injury report can be a few days old. `python model.py --out "DET:Jahmyr Gibbs"` treats a player as out for the upcoming week (and `--playing` does the opposite). It only applies to that run, nothing in the database changes.

   I thought about adding defensive scheme (man vs zone coverage) but left it out since nflverse's coverage data stops at 2025, so it can't tell you anything about this season's defenses.
2. **Score model** (`model.py`). A ridge regression predicts "how many points does this team score" from everything above, plus Elo difference, home field, rest and division games. Each game gets predicted from both sides, so you get a projected score for each team.
3. **Probabilities.** The real margin is treated like a bell curve around the projected margin, and how wide the curve is (about 12.9 points) comes from how far off the model usually is. That one curve prices everything: win chance, cover chance at any spread, and over chance at any total.

What the model learned (from the version trained on every finished game):

- **The starting QB matters most.** One standard deviation of QB rating is worth about 1.9 points, more than any team rating.
- **Injuries matter on both sides of the ball.** A banged up defense on the other side adds points, a banged up offense costs points.
- **Even star skill players are worth less than you'd think.** Losing a player who gets all of an offense's yards costs about 1.6 points, so a star running back with 39% of the yards is worth around 0.6 points. When Jahmyr Gibbs got ruled out in week 14 of 2026 the line moved half a point, which is about what the model says it should.
- **Wind lowers scoring** in outdoor games.
- The run and pass ratings overlap a lot (good teams are usually good at both), so their weights don't mean much on their own. What matters is their combined effect, which is measured below.
- **Home field is worth about 1.8 points**, less than the classic "3 points".
- Each extra day of rest over the other team is worth about 0.2 points, and division games score a little lower.

### How it's tested

Each season is predicted by a model trained only on the seasons before it (2018 gets predicted from 2016-17, and so on). That's how it works in real life, you never get to train on the future. The first season loaded is only used to warm up the ratings. Every prediction for a finished game in `game_predictions` is from a model that never saw that season.

### Report card (2018-2026, 2,434 games)

| | My model | Vegas closing line |
| --- | --- | --- |
| Average miss on final margin | 10.06 pts | **9.79 pts** |
| Brier score (win probability, lower is better) | 0.217 | **0.210** |
| Winners picked | 65.6% | **66.5%** |

What each version added, on the exact same games:

| | v1: team ratings + QB | v2: + matchups, injuries by snaps, weather | v3: + injuries by production |
| --- | --- | --- | --- |
| Winners picked | 64.9% | 65.5% | **65.6%** |
| Average miss on final margin | 10.07 | **10.06** | **10.06** |
| Against the spread, all games | 48.7% | **49.5%** | 49.4% |
| Against the spread, 3+ point edges | 51.0% (570 bets) | 51.9% (593 bets) | **52.1%** (602 bets) |

Version 2 moved every number the right way, just not by much. Version 3 barely changed anything overall: big injuries to skill players don't happen that often, and when they do the effect is smaller than you'd think (see above). I kept it because it's the right way to measure an injury and the late news override makes the model actually usable on game day.

Vegas beat my model on margin error every single season. That's expected since closing lines already include injuries, weather, news and a lot of professional money. Adding the QB rating closed some of the gap (winners picked went from 63.8% to 64.9%) and versions 2 and 3 closed a little more, up to 65.6%.

**Calibration is good from 50% up** (games the model gave 60-70% won 65.8% of the time). Between 30% and 50% it leans a little too far toward the home team.

### Would betting it have made money?

Flat 1 unit bets at closing prices, only betting when the model disagrees with the line by at least the threshold:

| Market | Threshold | Bets | Win % | ROI |
| --- | --- | --- | --- | --- |
| Spread | any disagreement | 2,434 | 49.4% | -4.6% |
| Spread | 3+ points | 602 | 52.1% | +0.5% |
| Spread | 4+ points | 318 | 53.7% | +3.7% |
| Total | 4+ points | 343 | 51.2% | -1.4% |
| Moneyline | EV > 5% | 1,478 | 35.5% | -7.6% |

You need 52.4% to break even at -110. The two spread rows that show a profit (3+ and 4+ point edges) are both within one standard error of break even (the 3+ row only made money because some closing prices were better than -110), and they're the best of 14 rows I tested, which is exactly how backtests fool people. I'm treating them as something to keep an eye on in future seasons, not a strategy. The full table is in `python model.py` and the dashboard.

Since Vegas beats the model on its own, the dashboard and API **blend** the model's probability with the market's (30% model by default) before working out expected value, and bet sizes are a quarter of Kelly, capped at 3% of your bankroll.

## Dashboard

```bash
streamlit run dashboard.py
```

- **This week**: projected scores, model vs Vegas win chances, spread and total edges, and the games where the model disagrees with Vegas the most.
- **Price a bet**: pick a game, market and side, then type in the line and odds your sportsbook has. It shows the win chance, break even, expected profit per $100 and a suggested bet size for your bankroll.
- **Track record**: the report card above, a calibration chart, and a running profit chart for any spread edge.

In the sidebar you can set your bankroll, how much to trust the model vs Vegas, the Kelly fraction, and how big an edge has to be to get flagged.

**This is for research and fun.** Sports betting is only legal in some places and in some forms, so check the rules where you live, and don't bet money you can't afford to lose.

## Getting started

You need Python 3.10+ and Docker (or any PostgreSQL 14+ you can connect to).

```bash
docker compose up -d                      # start Postgres on localhost:5432
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python ingest.py                          # makes the tables and loads 2015-2026
python model.py                           # backtest, save predictions, print the report card
psql "postgresql://nfl:nfl@localhost:5432/nfl" -f sql/02_queries.sql
streamlit run dashboard.py                # open the dashboard
```

**Every week** (new results, new lines, updated starting QBs): rerun `python ingest.py --seasons 2026 && python model.py`. Both are safe to rerun. Lines move all week so check again close to kickoff.

**Game day news:** if someone gets ruled out (or cleared) after the official injury report, add it for that run: `python model.py --out "DET:Jahmyr Gibbs" --playing "CHI:D'Andre Swift"`. Use the team abbreviation and the player's name, and repeat the flag for more players.

Upgrading an older database: just rerun `ingest.py`. It adds the new columns (`ALTER TABLE ... ADD COLUMN IF NOT EXISTS`) and the new tables.

To use a different database, set `DATABASE_URL` (or pass `--dsn`).

Running `ingest.py` again is safe, rows get upserted so nothing gets duplicated.

## API

```bash
uvicorn api:app --reload
```

Go to http://127.0.0.1:8000/docs to try everything out in the browser.

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Checks the database connection |
| `GET /players?q=mahomes` | Search players by name |
| `GET /players/{player_id}/seasons` | Regular season totals for each season |
| `GET /teams/{abbr}/seasons` | Record, scoring and against-the-spread results each season |
| `GET /leaders/passing?season=2023` | Best passers by EPA per attempt |
| `GET /predictions?season=2026&week=14` | Projected scores, win chances, Vegas lines and edges (leave both out for the next week) |
| `GET /bets/evaluate?game_id=...&market=spread&side=home&odds=-110&bankroll=500` | Win chance, break even, expected value and suggested bet size for one bet. Optional `line`, `model_weight`, `kelly` |
| `GET /model/backtest` | Model vs Vegas accuracy each season, and betting results by edge |

Every SQL parameter is bound, nothing ever gets string-formatted into a query.

## Tests

```bash
pytest                       # unit tests always run, API tests run if there's a loaded database
```

- `tests/test_ingest.py` checks the loader's helper functions (season parsing, blanks turning into NULL, no duplicate players) without needing a database or internet.
- `tests/test_features.py` checks the clue builder. The big ones: changing a game's result never changes that game's own clues, the injury factors only use snap counts and yards from earlier weeks, and a star counts for more than a role player when injuries are weighted by production.
- `tests/test_betting.py` checks the odds math (-110 breaks even at 52.4%, no-vig probabilities add up to 1, Kelly is zero when there's no edge and never goes over its cap).
- `tests/test_api.py` hits every endpoint against the real database and checks stuff like "wins + losses + ties = 17", "projected margin = home minus away", "a bet is never more than 3% of the bankroll", and that a late news override actually reaches the model.

CI runs all of them on every push.

## What I'd add next

- Track closing line value: save the line when a bet gets flagged and compare it to the closing line. Beating the close over and over is the best early sign of a real edge.
- Try gradient boosting or a Poisson score model against the ridge model, using the same backtest.
- Load play-by-play data into its own table and write queries on top of it.
- Hook Tableau or Power BI up to Postgres and build a dashboard from the queries.
- Run `EXPLAIN ANALYZE` on the slower queries before and after adding indexes and write up what changed.
- Swap `executemany` for `COPY` into a staging table and see how much faster loading gets.

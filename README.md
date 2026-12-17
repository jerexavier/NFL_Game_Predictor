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

1. **Build clues for each game** (`features.py`). Games are processed in kickoff order, and each game's clues are saved *before* its result is used, so a game can never see its own score. `tests/test_features.py` checks this.
2. **Predict each team's points** (`model.py`). A ridge regression turns the clues into a projected score for both teams.
3. **Turn the score into probabilities.** The real margin is treated as a bell curve around the projected margin (about 12.9 points wide). That one curve gives the win chance, the cover chance at any spread and the over chance at any total.

The clues it uses:

- **Team ratings:** points scored and allowed, offensive and defensive EPA per play (recent games count more) and an Elo rating. Ratings get pulled 40% back toward average each offseason.
- **Starting QB rating:** EPA per dropback, assumed backup level until he's played enough.
- **Matchups:** each team's run and pass game against the other team's run and pass defense, plus pass protection vs pass rush.
- **Injuries:** players listed Out, Doubtful or Questionable, weighted by how much they play and how many of their team's yards they get.
- **Other stuff:** home field, rest days, division games and weather.

If someone gets ruled out after the injury report, `python model.py --out "DET:Jahmyr Gibbs"` treats him as out for that run (`--playing` does the opposite).

What the model learned:

- **The starting QB matters most.** One standard deviation of QB rating is worth about 1.9 points.
- **Home field is worth about 1.8 points**, less than the usual "3 points".
- **Star skill players are worth less than you'd think.** A running back with 39% of his team's yards is worth about 0.6 points.
- Each extra day of rest is worth about 0.2 points, and wind lowers scoring.

### How it's tested

Each season is predicted by a model trained only on the seasons before it, just like real life where you can't train on the future.

### Report card (2018-2026, 2,434 games)

| | My model | Vegas closing line |
| --- | --- | --- |
| Average miss on final margin | 10.06 pts | **9.79 pts** |
| Brier score (lower is better) | 0.217 | **0.210** |
| Winners picked | 65.6% | **66.5%** |

Vegas wins on every number, which makes sense since the closing line already has all the news and a lot of professional money behind it. Each version of my model got a little closer:

| | v1: team ratings + QB | v2: + matchups, injuries, weather | v3: + injuries by production |
| --- | --- | --- | --- |
| Winners picked | 64.9% | 65.5% | **65.6%** |
| Against the spread, 3+ point edges | 51.0% (570 bets) | 51.9% (593 bets) | **52.1%** (602 bets) |

The win chances are reliable from 50% up (games it gave 60-70% won 65.8% of the time).

### Would betting it have made money?

Flat 1 unit bets at closing prices, only when the model disagrees with the line by at least the threshold:

| Market | Threshold | Bets | Win % | ROI |
| --- | --- | --- | --- | --- |
| Spread | any disagreement | 2,434 | 49.4% | -4.6% |
| Spread | 3+ points | 602 | 52.1% | +0.5% |
| Spread | 4+ points | 318 | 53.7% | +3.7% |
| Total | 4+ points | 343 | 51.2% | -1.4% |
| Moneyline | EV > 5% | 1,478 | 35.5% | -7.6% |

You need 52.4% to break even at -110. The spread rows that made money are close enough to break even that they could be luck, so I'm tracking them, not treating them as a strategy. Because Vegas is more accurate, the dashboard blends the model with the market (30% model) and keeps bet sizes small (quarter Kelly, max 3% of your bankroll).

## Dashboard

```bash
streamlit run dashboard.py
```

- **This week:** projected scores, win chances and the games where the model disagrees with Vegas the most
- **Price a bet:** type in your sportsbook's line and odds to get the win chance, expected profit and a bet size
- **Track record:** the report card, a calibration chart and a running profit chart

**This is for research and fun.** Sports betting is only legal in some places, so check your local rules and don't bet money you can't afford to lose.

## Getting started

You need Python 3.10+ and Docker (or any PostgreSQL 14+).

```bash
docker compose up -d                      # start Postgres on localhost:5432
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python ingest.py                          # make the tables and load 2015-2026
python model.py                           # backtest, save predictions, print the report card
psql "postgresql://nfl:nfl@localhost:5432/nfl" -f sql/02_queries.sql
streamlit run dashboard.py                # open the dashboard
```

Every week, run `python ingest.py --seasons 2026 && python model.py` to get new results, lines and starting QBs. Both are safe to rerun. To use a different database, set `DATABASE_URL`.

## API

```bash
uvicorn api:app --reload
```

Go to http://127.0.0.1:8000/docs to try everything in the browser.

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Checks the database connection |
| `GET /players?q=mahomes` | Search players by name |
| `GET /players/{player_id}/seasons` | A player's regular season totals |
| `GET /teams/{abbr}/seasons` | A team's record, scoring and against-the-spread results |
| `GET /leaders/passing?season=2023` | Best passers by EPA per attempt |
| `GET /predictions?season=2026&week=14` | Projected scores, win chances and Vegas lines |
| `GET /bets/evaluate?game_id=...&market=spread&side=home&odds=-110&bankroll=500` | Win chance, expected value and bet size for one bet |
| `GET /model/backtest` | Model vs Vegas results |

## Tests

```bash
pytest       # API tests only run if there's a loaded database
```

- `test_ingest.py`: the loader's helper functions
- `test_features.py`: a game's own result never leaks into its clues
- `test_betting.py`: the odds and bet sizing math
- `test_api.py`: every endpoint against the real database

GitHub Actions runs them all on every push.

## What I'd add next

- Track closing line value (save the line when a bet gets flagged and compare it to where it closes)
- Try gradient boosting or a Poisson model against the ridge model
- Add player prop predictions using the player stats already in the database

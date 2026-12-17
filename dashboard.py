# the screen you actually look at
# a web page with 3 tabs: this weeks predictions, a bet calculator, and the models track record.
# start it with: streamlit run dashboard.py
"""Streamlit dashboard: this week's projections, a bet calculator, and the model's track record.

Run it:
    streamlit run dashboard.py

Needs a loaded database with predictions:
    python ingest.py --seasons 2015-2026 && python model.py
"""
from __future__ import annotations

import os

import altair as alt
import pandas as pd
import psycopg
import streamlit as st

import betting
import board
import model

# database address and chart colors
DSN = os.environ.get("DATABASE_URL", "postgresql://nfl:nfl@localhost:5432/nfl")
SERIES = "#257de0"     # one series per chart so one color
MUTED = "#9c9c9c"

st.set_page_config(page_title="NFL Game Model", layout="wide")


# which weeks have predictions? (cached for 10 min so the page stays fast)
@st.cache_data(ttl=600)
def get_weeks() -> tuple[pd.DataFrame, tuple[int, int] | None]:
    with psycopg.connect(DSN) as conn:
        weeks = model.fetch_df(conn, """
            SELECT DISTINCT g.season, g.week FROM game_predictions p JOIN games g USING (game_id)
            ORDER BY g.season DESC, g.week DESC""")
        return weeks, board.next_week(conn)


# one weeks predictions and lines
@st.cache_data(ttl=600)
def get_board(season: int, week: int) -> pd.DataFrame:
    with psycopg.connect(DSN) as conn:
        return board.load_board(conn, season, week)


# all finished games with predictions, for the track record tab
@st.cache_data(ttl=600)
def get_graded() -> pd.DataFrame:
    with psycopg.connect(DSN) as conn:
        return model.load_graded(conn)


# stop early with a message if model.py hasnt been run yet
weeks, nxt = get_weeks()
if weeks.empty:
    st.error("No predictions found. Run `python model.py` first.")
    st.stop()

# sidebar: pick a week and set bankroll, how much to trust the model, and bet sizing
# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    seasons = sorted(weeks["season"].unique(), reverse=True)
    default_season = nxt[0] if nxt else seasons[0]
    season = st.selectbox("Season", seasons, index=seasons.index(default_season))
    season_weeks = sorted(weeks.loc[weeks["season"] == season, "week"])
    default_week = nxt[1] if nxt and nxt[0] == season else season_weeks[-1]
    week = st.selectbox("Week", season_weeks, index=season_weeks.index(default_week))

    st.divider()
    bankroll = st.number_input("Bankroll ($)", min_value=0.0, value=500.0, step=50.0)
    model_weight = st.slider(
        "Trust in model vs market", 0.0, 1.0, 0.3, 0.05,
        help="0 = use the market's own odds (never shows an edge); 1 = use the model alone. "
             "The backtest shows the market is more accurate, so keep this low.")
    kelly_mult = st.slider("Kelly fraction", 0.05, 1.0, 0.25, 0.05,
                           help="Share of the full-Kelly stake. Quarter Kelly is a common, safer choice.")
    min_edge = st.slider("Flag spread/total edges of at least (points)", 0.0, 6.0, 3.0, 0.5)
    st.caption("For research and entertainment. The backtest says this model does not beat "
               "closing lines reliably. Bet only where it's legal, and only what you can afford to lose.")

st.title("NFL Game Model")
tab_week, tab_calc, tab_record = st.tabs(["This week", "Price a bet", "Track record"])

# tab 1: table of this weeks games and the biggest disagreements with vegas
# ---------------------------------------------------------------- this week
df = get_board(season, week)
with tab_week:
    st.subheader(f"{season} season, week {week}")
    if df.empty:
        st.info("No predictions for this week.")
    else:
        trained = df["trained_through"].max()
        st.caption(f"Model {df['model_version'].iloc[0]}, trained through {trained}. "
                   "Past games show out-of-sample predictions from the walk-forward backtest.")
        view = pd.DataFrame({
            "Kickoff": df["gameday"],
            "Matchup": df["away_team"] + " @ " + df["home_team"],
            "QBs (away / home)": df["away_qb_name"].fillna("?") + " / " + df["home_qb_name"].fillna("?"),
            "Projected": df["away_proj"].round(1).astype(str) + " - " + df["home_proj"].round(1).astype(str),
            "Home win % (model)": (100 * df["home_win_prob"]).round(1),
            "Home win % (market)": (100 * df["market_home_prob"]).round(1),
            "Spread (home)": (-df["spread_line"]).map(lambda x: f"{x:+.1f}" if pd.notna(x) else ""),
            "Spread edge": df["spread_edge"].round(1),
            "Total": df["total_line"],
            "Total edge": df["total_edge"].round(1),
            "Final": df.apply(lambda r: f"{r.away_score:.0f} - {r.home_score:.0f}"
                              if pd.notna(r.home_score) else "", axis=1),
        })
        st.dataframe(view, hide_index=True, width="stretch")
        st.caption("Spread is shown the sportsbook way from the home side (-3.0 = home favored by 3). "
                   "Spread edge > 0 means the model likes the home side more than the market; "
                   "total edge > 0 leans over.")

        plays = []
        for r in df[df["home_score"].isna()].itertuples():
            if pd.notna(r.spread_edge) and abs(r.spread_edge) >= min_edge:
                side = r.home_team if r.spread_edge > 0 else r.away_team
                line = -r.spread_line if r.spread_edge > 0 else r.spread_line
                plays.append(f"**{side} {line:+.1f}** ({r.away_team} @ {r.home_team}): "
                             f"model edge {abs(r.spread_edge):.1f} pts")
            if pd.notna(r.total_edge) and abs(r.total_edge) >= min_edge:
                ou = "Over" if r.total_edge > 0 else "Under"
                plays.append(f"**{ou} {r.total_line}** ({r.away_team} @ {r.home_team}): "
                             f"model edge {abs(r.total_edge):.1f} pts")
        st.markdown("#### Biggest disagreements with the market")
        if plays:
            st.markdown("\n".join(f"- {p}" for p in plays))
            st.caption("A disagreement is not automatically a good bet: the market knows about injuries, "
                       "weather and news this model doesn't. Check the Track record tab before trusting these.")
        else:
            st.write("None above your threshold for unplayed games this week.")

# tab 2: type in your sportsbooks odds and see if the bet is worth it
# ---------------------------------------------------------------- calculator
with tab_calc:
    if df.empty:
        st.info("No games this week.")
    else:
        st.write("Enter the price your sportsbook is offering. Lines move, so use your book's current number.")
        labels = {r.game_id: f"{r.away_team} @ {r.home_team} ({r.gameday})" for r in df.itertuples()}
        gid = st.selectbox("Game", list(labels), format_func=labels.get)
        row = df[df["game_id"] == gid].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        market = c1.selectbox("Market", ["moneyline", "spread", "total"])
        if market == "total":
            side = c2.selectbox("Side", ["over", "under"])
            default_line = float(row["total_line"]) if pd.notna(row["total_line"]) else 44.5
            line = c3.number_input("Total", value=default_line, step=0.5)
            default_odds = row["over_odds"] if side == "over" else row["under_odds"]
        else:
            side = c2.selectbox("Side", ["home", "away"],
                                format_func=lambda s: row["home_team"] if s == "home" else row["away_team"])
            if market == "spread":
                book_line = -row["spread_line"] if side == "home" else row["spread_line"]
                shown = c3.number_input(f"Spread for {row[side + '_team']}",
                                        value=float(book_line) if pd.notna(book_line) else 0.0, step=0.5)
                line = -shown if side == "home" else shown       # back to the nflverse way of writing spreads
                default_odds = row[f"{side}_spread_odds"]
            else:
                line = None
                c3.write("")
                default_odds = row[f"{side}_moneyline"]
        odds = c4.number_input("American odds", value=int(default_odds) if pd.notna(default_odds) else -110,
                               step=5)
        try:
            model_p, market_p = board.side_probability(row, market, side, line)
            p = betting.blend_prob(model_p, market_p, model_weight)
            res = betting.evaluate_bet(p, odds, bankroll, kelly_mult)
        except ValueError as e:
            st.error(str(e))
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Win probability used", f"{100 * p:.1f}%",
                      help=f"Model alone: {100 * model_p:.1f}%" +
                           (f", market: {100 * market_p:.1f}%" if market_p is not None else ""))
            m2.metric("Break-even at these odds", f"{100 * res['break_even_prob']:.1f}%")
            m3.metric("Expected value per $100", f"${100 * res['ev_per_unit']:+.2f}")
            m4.metric("Suggested stake", f"${res['suggested_stake']:.2f}",
                      help=f"{kelly_mult:g}x Kelly, capped at 3% of bankroll")
            if res["ev_per_unit"] <= 0:
                st.write("No edge at this price: the odds pay less than the win probability is worth.")

# tab 3: how the model has done on old games it never saw
# ---------------------------------------------------------------- track record
with tab_record:
    g = get_graded()
    if g.empty:
        st.info("No graded games yet.")
    else:
        acc = model.accuracy_table(g)
        overall = acc.loc["all"]
        st.write(f"Every number here is out-of-sample: each season was predicted by a model trained "
                 f"only on earlier seasons ({int(overall['games']):,} games, "
                 f"{g['season'].min()}-{g['season'].max()}).")
        k1, k2, k3 = st.columns(3)
        k1.metric("Avg miss on margin (model)", f"{overall['model_margin_mae']:.2f} pts",
                  f"{overall['model_margin_mae'] - overall['market_margin_mae']:+.2f} vs market",
                  delta_color="inverse")
        k2.metric("Brier score (model)", f"{overall['model_brier']:.3f}",
                  f"{overall['model_brier'] - overall['market_brier']:+.3f} vs market", delta_color="inverse")
        k3.metric("Winners picked (model)", f"{100 * overall['model_pick_acc']:.1f}%",
                  f"{100 * (overall['model_pick_acc'] - overall['market_pick_acc']):+.1f} pts vs market")

        left, right = st.columns(2)
        with left:
            st.markdown("#### Calibration")
            cal = model.calibration_table(g)
            cal = cal[cal["games"] >= 10]
            diag = pd.DataFrame({"x": [0, 1], "y": [0, 1]})
            ref = alt.Chart(diag).mark_line(color=MUTED, strokeDash=[4, 4], strokeWidth=1).encode(
                x="x:Q", y="y:Q")
            pts = alt.Chart(cal).mark_line(color=SERIES, strokeWidth=2, point=alt.OverlayMarkDef(size=80)).encode(
                x=alt.X("predicted:Q", title="Model's home win probability", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                y=alt.Y("actual:Q", title="How often home actually won", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("predicted:Q", format=".1%", title="Predicted"),
                         alt.Tooltip("actual:Q", format=".1%", title="Actual"),
                         alt.Tooltip("games:Q", title="Games")])
            st.altair_chart((ref + pts).properties(height=340), width="stretch")
            st.caption("Dashed line = perfect calibration. Where the blue line sits off it, the model's "
                       "probabilities ran too high or too low.")

        with right:
            st.markdown("#### If you had bet every flagged spread")
            n = st.select_slider("Minimum spread edge (points)", [0, 1, 2, 3, 4], value=3)
            d = g.sort_values(["season", "week", "game_id"]).copy()
            diff = d["proj_margin"] - d["spread_line"]
            pick = pd.Series(0, index=d.index).mask(diff >= max(n, 1e-9), 1).mask(diff <= -max(n, 1e-9), -1)
            res = (d["margin"] - d["spread_line"]) * pick
            odds = d["home_spread_odds"].where(pick == 1, d["away_spread_odds"]).fillna(-110)
            dec = odds.map(betting.american_to_decimal)
            d["profit"] = 0.0
            d.loc[(pick != 0) & (res > 0), "profit"] = dec - 1
            d.loc[(pick != 0) & (res < 0), "profit"] = -1.0
            d = d[pick != 0]
            d["bet_number"] = range(1, len(d) + 1)
            d["units"] = d["profit"].cumsum()
            line_chart = alt.Chart(d).mark_line(color=SERIES, strokeWidth=2).encode(
                x=alt.X("bet_number:Q", title="Bets placed, in date order"),
                y=alt.Y("units:Q", title="Profit (units)"),
                tooltip=[alt.Tooltip("game_id:N", title="Game"), alt.Tooltip("units:Q", format="+.1f", title="Units")])
            zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED, strokeWidth=1).encode(y="y:Q")
            st.altair_chart((zero + line_chart).properties(height=340), width="stretch")
            wins, losses = int((d["profit"] > 0).sum()), int((d["profit"] < 0).sum())
            st.caption(f"{len(d)} bets, {wins}-{losses} ({100 * wins / max(wins + losses, 1):.1f}%), "
                       f"{d['profit'].sum():+.1f} units. Break-even at -110 is 52.4%.")

        st.markdown("#### All markets and thresholds")
        bt = model.betting_backtest(g)
        bt["win_pct"] = (100 * bt["win_pct"]).round(1)
        bt["roi"] = (100 * bt["roi"]).round(1)
        bt["profit"] = bt["profit"].round(1)
        st.dataframe(bt.rename(columns={"win_pct": "win %", "roi": "ROI %", "profit": "profit (units)"}),
                     hide_index=True, width="stretch")
        st.caption("Testing many thresholds and keeping the best one is how backtests fool people. "
                   "A result needs hundreds of bets AND a win rate well clear of 52.4% before it means much.")

        st.markdown("#### Season by season")
        show = acc.reset_index(names="season")
        show["season"] = show["season"].astype(str)
        st.dataframe(show.round(3), hide_index=True, width="stretch")

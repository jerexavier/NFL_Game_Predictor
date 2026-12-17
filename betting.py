# the betting calculator
# turns odds into percentages, takes out the sportsbooks cut, and figures out
# if a bet is worth it and how much to bet. just numbers in, numbers out
"""Betting math: odds conversion, removing the bookmaker's cut, expected value, bet sizing.

Pure functions only (numbers in, numbers out), so every one is unit-tested in
tests/test_betting.py. The API and the dashboard both import from here.

Quick glossary
--------------
American odds   -150 means "risk 150 to win 100"; +130 means "risk 100 to win 130".
Decimal odds    total payout per 1 staked, stake included. -150 -> 1.667, +130 -> 2.30.
Implied prob    the win probability at which a bet breaks even: 1 / decimal odds.
Vig / juice     the bookmaker's margin. Both sides of a -110/-110 spread imply 52.4%,
                which adds to 104.8%; the extra 4.8% is the book's edge.
No-vig prob     implied probabilities rescaled so the two sides add to 100%:
                the market's actual opinion, with the fee taken out.
EV              expected profit per 1 staked: p * (decimal - 1) - (1 - p).
                Positive only when your probability beats the implied one.
Kelly           the stake (as a share of bankroll) that maximizes long-run growth
                IF your probability is right. Models are never exactly right, so
                this project uses a fraction of Kelly and a hard cap.
"""
from __future__ import annotations

import math

# the normal price on a spread or total bet
STANDARD_VIG_ODDS = -110  # the normal price on spreads and totals


# -150 / +130 style odds -> total payout per $1
def american_to_decimal(odds: float) -> float:
    if odds == 0 or -100 < odds < 100:
        raise ValueError(f"not valid American odds: {odds}")
    return 1 + (odds / 100 if odds > 0 else 100 / -odds)


# total payout per $1 -> -150 / +130 style odds
def decimal_to_american(dec: float) -> float:
    if dec <= 1:
        raise ValueError(f"decimal odds must be > 1: {dec}")
    return (dec - 1) * 100 if dec >= 2 else -100 / (dec - 1)


# how often a bet has to win to break even at these odds
def implied_prob(odds: float) -> float:
    """Break-even win probability for American odds (vig included)."""
    return 1 / american_to_decimal(odds)


# what the market actually thinks about both sides, with the books cut taken out
def no_vig_probs(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Market probabilities for both sides of a two-way bet with the vig removed."""
    pa, pb = implied_prob(odds_a), implied_prob(odds_b)
    return pa / (pa + pb), pb / (pa + pb)


# avg profit per $1 bet, if your win chance is right
def expected_value(prob: float, odds: float) -> float:
    """Expected profit per 1 unit staked, given your win probability (pushes ignored)."""
    dec = american_to_decimal(odds)
    return prob * (dec - 1) - (1 - prob)


# how much of your bankroll to bet (small capped amount, 0 if theres no edge)
def kelly_fraction(prob: float, odds: float, fraction: float = 0.25, cap: float = 0.03) -> float:
    """Suggested stake as a share of bankroll. 0 when the bet has no edge.

    Full Kelly is (b*p - q) / b with b = decimal - 1 and q = 1 - p. It is
    multiplied by `fraction` (quarter Kelly by default) because the probability
    comes from a model with real error, and full Kelly on an overconfident
    estimate loses money fast. `cap` is a hard ceiling per bet (3% by default).
    """
    b = american_to_decimal(odds) - 1
    full = (b * prob - (1 - prob)) / b
    return max(0.0, min(cap, full * fraction))


# bell curve math the probability functions below use
def normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# chance the real result beats a number (0 = win, a spread, or a total)
def prob_margin_above(proj_margin: float, line: float, sd: float) -> float:
    """P(actual margin > line) when margin ~ Normal(proj_margin, sd).

    Used for every market the model prices:
      home wins outright      prob_margin_above(proj_margin, 0, sd)
      home covers -3.5        prob_margin_above(proj_margin, 3.5, sd)
      over 44.5 total points  prob_margin_above(proj_total, 44.5, total_sd)
    NFL margins are lumpy (3 and 7 are common) so a normal curve is an
    approximation; it is close enough away from those key numbers, and the
    backtest in model.py shows how well calibrated it actually is.
    """
    return 1 - normal_cdf((line - proj_margin) / sd)


# chance a side covers the spread
def spread_cover_prob(proj_margin: float, spread_line: float, sd: float, side: str) -> float:
    """Probability that `side` ('home' or 'away') covers.

    spread_line follows nflverse: positive = HOME favored by that many points.
    Home covers when (home - away) > spread_line; away covers when it is below.
    """
    p_home = prob_margin_above(proj_margin, spread_line, sd)
    return p_home if side == "home" else 1 - p_home


# mix the models chance with the markets (the market is usually more accurate)
def blend_prob(model_prob: float, market_prob: float | None, model_weight: float) -> float:
    """Mix the model's probability with the market's no-vig probability.

    The backtest (python model.py) shows the closing market is more accurate than
    this model on its own, so the dashboard defaults to trusting the model only
    partly. model_weight = 1 is pure model; 0 is pure market (and therefore
    never shows an edge). With no market price available the model is used as is.
    """
    if market_prob is None or (isinstance(market_prob, float) and math.isnan(market_prob)):
        return model_prob
    return model_weight * model_prob + (1 - model_weight) * market_prob


# everything about one bet in one spot: chance, break even, profit, stake
def evaluate_bet(prob: float, odds: float, bankroll: float = 0.0,
                 kelly_mult: float = 0.25, cap: float = 0.03) -> dict:
    """Everything the dashboard shows for one bet, in one dict."""
    stake_share = kelly_fraction(prob, odds, kelly_mult, cap)
    return {
        "model_prob": prob,
        "odds": odds,
        "break_even_prob": implied_prob(odds),
        "edge": prob - implied_prob(odds),
        "ev_per_unit": expected_value(prob, odds),
        "kelly_share": stake_share,
        "suggested_stake": round(stake_share * bankroll, 2),
    }

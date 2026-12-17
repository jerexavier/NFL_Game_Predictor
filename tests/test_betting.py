# checks the betting calculators math.
# like -110 odds breaking even at 52.4%, and a bet with no edge getting a $0 stake
"""Unit tests for the betting math (pure functions, no database)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import betting  # noqa: E402


def test_american_to_decimal():
    assert betting.american_to_decimal(+150) == pytest.approx(2.5)
    assert betting.american_to_decimal(-200) == pytest.approx(1.5)
    assert betting.american_to_decimal(+100) == pytest.approx(2.0)


@pytest.mark.parametrize("bad", [0, 50, -99])
def test_invalid_american_odds_rejected(bad):
    with pytest.raises(ValueError):
        betting.american_to_decimal(bad)


@pytest.mark.parametrize("odds", [-300, -110, +100, +250])
def test_decimal_round_trip(odds):
    assert betting.decimal_to_american(betting.american_to_decimal(odds)) == pytest.approx(odds)


def test_standard_vig_break_even_is_52_4_percent():
    assert betting.implied_prob(-110) == pytest.approx(0.5238, abs=1e-4)


def test_no_vig_probs_sum_to_one_and_split_evenly_for_equal_prices():
    a, b = betting.no_vig_probs(-110, -110)
    assert (a, b) == pytest.approx((0.5, 0.5))
    a, b = betting.no_vig_probs(-200, +170)
    assert a + b == pytest.approx(1.0)
    assert a > 0.6


def test_expected_value():
    assert betting.expected_value(0.5, +100) == pytest.approx(0.0)       # fair coin at even money
    assert betting.expected_value(0.5, -110) == pytest.approx(-0.04545, abs=1e-4)  # the vig
    assert betting.expected_value(0.6, +100) == pytest.approx(0.2)


def test_kelly_is_zero_without_edge_and_capped_with_one():
    assert betting.kelly_fraction(0.5, -110) == 0.0
    assert betting.kelly_fraction(0.40, +100) == 0.0
    # full kelly at 60% even money is 20%, a quarter is 5%, the 3% cap wins
    assert betting.kelly_fraction(0.6, +100, fraction=0.25, cap=0.03) == pytest.approx(0.03)
    assert betting.kelly_fraction(0.6, +100, fraction=0.1, cap=1.0) == pytest.approx(0.02)


def test_margin_probability_is_symmetric():
    assert betting.prob_margin_above(0, 0, 13) == pytest.approx(0.5)
    assert betting.prob_margin_above(3, 0, 13) == pytest.approx(1 - betting.prob_margin_above(-3, 0, 13))
    assert betting.prob_margin_above(7, 0, 13) > 0.7


def test_spread_cover_sides_add_to_one():
    home = betting.spread_cover_prob(proj_margin=4, spread_line=3, sd=13, side="home")
    away = betting.spread_cover_prob(proj_margin=4, spread_line=3, sd=13, side="away")
    assert home + away == pytest.approx(1.0)
    assert home > 0.5          # model has home winning by more than the 3 point line


def test_blend_prob():
    assert betting.blend_prob(0.7, 0.5, 0.3) == pytest.approx(0.56)
    assert betting.blend_prob(0.7, None, 0.3) == 0.7          # no market price so just use the model
    assert betting.blend_prob(0.7, 0.5, 0.0) == 0.5           # zero trust so its just the market


def test_evaluate_bet_stake_scales_with_bankroll():
    res = betting.evaluate_bet(0.6, +100, bankroll=1000, kelly_mult=0.1, cap=1.0)
    assert res["suggested_stake"] == pytest.approx(20.0)
    assert res["edge"] == pytest.approx(0.1)

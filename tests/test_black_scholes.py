"""Sanity tests: known textbook values, parity, and finite-difference Greeks."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from black_scholes import OptionContract, delta, gamma, implied_volatility, price, theta, vega
from monte_carlo import monte_carlo_price


@pytest.fixture
def atm():
    return dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20)


def test_known_call_price(atm):
    """Hull, 'Options, Futures, and Other Derivatives' style ATM example."""
    opt = OptionContract(**atm, option_type="call")
    assert price(opt) == pytest.approx(10.4506, abs=1e-3)


def test_known_put_price(atm):
    opt = OptionContract(**atm, option_type="put")
    assert price(opt) == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity(atm):
    c = price(OptionContract(**atm, option_type="call"))
    p = price(OptionContract(**atm, option_type="put"))
    expected = atm["S"] - atm["K"] * math.exp(-atm["r"] * atm["T"])
    assert c - p == pytest.approx(expected, abs=1e-9)


def test_call_delta_finite_diff(atm):
    h = 1e-4
    base = OptionContract(**atm, option_type="call")
    up = OptionContract(**{**atm, "S": atm["S"] + h}, option_type="call")
    dn = OptionContract(**{**atm, "S": atm["S"] - h}, option_type="call")
    fd = (price(up) - price(dn)) / (2 * h)
    assert delta(base) == pytest.approx(fd, abs=1e-5)


def test_gamma_finite_diff(atm):
    h = 1e-2
    base = OptionContract(**atm, option_type="call")
    up = OptionContract(**{**atm, "S": atm["S"] + h}, option_type="call")
    dn = OptionContract(**{**atm, "S": atm["S"] - h}, option_type="call")
    fd = (price(up) - 2 * price(base) + price(dn)) / (h * h)
    assert gamma(base) == pytest.approx(fd, abs=1e-4)


def test_vega_finite_diff(atm):
    h = 1e-5
    base = OptionContract(**atm, option_type="call")
    up = OptionContract(**{**atm, "sigma": atm["sigma"] + h}, option_type="call")
    dn = OptionContract(**{**atm, "sigma": atm["sigma"] - h}, option_type="call")
    fd = (price(up) - price(dn)) / (2 * h)
    assert vega(base) == pytest.approx(fd, abs=1e-3)


def test_theta_finite_diff(atm):
    h = 1e-5
    base = OptionContract(**atm, option_type="call")
    # Theta is dV/dt; as t increases, T decreases. Finite-diff w.r.t. T then negate.
    up = OptionContract(**{**atm, "T": atm["T"] + h}, option_type="call")
    dn = OptionContract(**{**atm, "T": atm["T"] - h}, option_type="call")
    fd = -(price(up) - price(dn)) / (2 * h)
    assert theta(base) == pytest.approx(fd, abs=1e-3)


def test_monte_carlo_matches_analytical(atm):
    opt = OptionContract(**atm, option_type="call")
    bs = price(opt)
    res = monte_carlo_price(opt, n_paths=500_000, seed=42)
    # MC estimate should be within ~3 standard errors of the true value.
    assert abs(res.price - bs) < 3 * res.std_error
    assert res.ci_low <= bs <= res.ci_high


def test_implied_vol_roundtrip(atm):
    opt = OptionContract(**atm, option_type="call")
    bs = price(opt)
    iv = implied_volatility(bs, S=atm["S"], K=atm["K"], T=atm["T"], r=atm["r"], option_type="call")
    assert iv == pytest.approx(atm["sigma"], abs=1e-6)


def test_zero_time_intrinsic(atm):
    # At T=0 the call is worth max(S-K, 0)
    args = {**atm, "T": 0.0}
    c = OptionContract(**args, option_type="call")
    p = OptionContract(**args, option_type="put")
    assert price(c) == max(args["S"] - args["K"], 0.0)
    assert price(p) == max(args["K"] - args["S"], 0.0)

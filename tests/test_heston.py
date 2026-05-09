"""Tests for Heston pricing, MC, and calibration."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from black_scholes import OptionContract, price as bs_price
from heston import (
    HestonParams,
    heston_mc_price,
    heston_price,
    implied_vol_from_heston,
)
from heston_calibration import calibrate_heston


@pytest.fixture
def base():
    return dict(S=100.0, K=100.0, T=1.0, r=0.05, q=0.0)


def test_heston_reduces_to_bsm(base):
    """Heston with sigma_v -> 0 and v0 = sigma^2 should match BSM."""
    sigma = 0.20
    p = HestonParams(kappa=2.0, theta=sigma ** 2, sigma_v=1e-4, rho=0.0, v0=sigma ** 2)
    h = heston_price(base["S"], base["K"], base["T"], base["r"], base["q"], p, "call")
    b = bs_price(OptionContract(
        S=base["S"], K=base["K"], T=base["T"], r=base["r"], sigma=sigma, q=base["q"]
    ))
    assert h == pytest.approx(b, abs=1e-4)


def test_heston_put_call_parity(base):
    """C - P = S e^{-qT} - K e^{-rT} should hold under Heston too."""
    p = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.7, v0=0.04)
    c = heston_price(base["S"], base["K"], base["T"], base["r"], base["q"], p, "call")
    put = heston_price(base["S"], base["K"], base["T"], base["r"], base["q"], p, "put")
    expected = base["S"] * math.exp(-base["q"] * base["T"]) - base["K"] * math.exp(-base["r"] * base["T"])
    assert c - put == pytest.approx(expected, abs=1e-6)


def test_heston_implies_negative_skew():
    """rho < 0 should produce a negative-skew smile (low strikes have higher IV)."""
    p = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.7, v0=0.04)
    iv_low = implied_vol_from_heston(100.0, 80.0, 1.0, 0.05, 0.0, p, "call")
    iv_high = implied_vol_from_heston(100.0, 120.0, 1.0, 0.05, 0.0, p, "call")
    assert iv_low > iv_high


def test_heston_mc_matches_analytical(base):
    """Heston MC should be within ~3 standard errors of the semi-analytic price."""
    p = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.7, v0=0.04)
    ana = heston_price(base["S"], base["K"], base["T"], base["r"], base["q"], p, "call")
    res = heston_mc_price(
        base["S"], base["K"], base["T"], base["r"], base["q"], p,
        "call", n_paths=80_000, n_steps=100, seed=42,
    )
    assert abs(res.price - ana) < 3 * res.std_error


def test_control_variate_reduces_variance(base):
    """The BS control variate should reduce SE versus plain MC at the same N."""
    p = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.4, rho=-0.5, v0=0.04)
    common = dict(
        S=base["S"], K=base["K"], T=base["T"], r=base["r"], q=base["q"],
        n_paths=20_000, n_steps=100, antithetic=False, seed=7,
    )
    res_cv = heston_mc_price(**common, p=p, option_type="call", control_variate=True)
    res_no = heston_mc_price(**common, p=p, option_type="call", control_variate=False)
    assert res_cv.std_error < res_no.std_error


def test_calibration_fits_smile(base):
    """Calibration should reproduce the input smile to high accuracy.

    Heston parameters are *not* uniquely identified from a single-expiry
    smile in general (kappa, theta, sigma_v have partly redundant effects),
    so we test what actually matters in practice: that the calibrated model
    reprices the market quotes within tight tolerance, in both price and
    implied-vol space.
    """
    true = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.7, v0=0.04)
    strikes = np.array([80, 85, 90, 95, 100, 105, 110, 115, 120], dtype=float)
    market = np.array([
        heston_price(base["S"], K, base["T"], base["r"], base["q"], true, "call")
        for K in strikes
    ])
    guess = HestonParams(kappa=1.0, theta=0.06, sigma_v=0.3, rho=-0.3, v0=0.05)
    res = calibrate_heston(
        base["S"], strikes, base["T"], base["r"], market,
        q=base["q"], initial_guess=guess,
    )
    assert res.success
    # Smile fit must be tight: <5 bps RMSE in IV space, <1c RMSE in price space.
    assert res.rmse_iv < 5e-4
    assert res.rmse_price < 1e-2

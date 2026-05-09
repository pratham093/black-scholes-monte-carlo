"""
Heston model calibration to a market vol smile.

Given a set of observed call prices (or implied vols) at strikes K_i for a
single expiry T, solve for Heston parameters (kappa, theta, sigma_v, rho, v0)
that reproduce the smile in a least-squares sense.

We fit on *price* differences weighted by 1/vega so the residuals are
roughly in implied-vol units. This avoids the calibration being dominated
by deep-ITM contracts, which carry large absolute prices but contribute
little vol information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from black_scholes import OptionContract, vega
from heston import HestonParams, heston_price, implied_vol_from_heston


@dataclass
class CalibrationResult:
    params: HestonParams
    rmse_price: float          # root-mean-square error in price space
    rmse_iv: float             # root-mean-square error in implied-vol space
    market_iv: np.ndarray
    fitted_iv: np.ndarray
    n_iterations: int
    success: bool
    message: str


def _params_from_x(x: np.ndarray) -> HestonParams:
    # Optimise in unconstrained log-space for the strictly-positive params,
    # and a tanh map for rho in (-1, 1). This keeps the optimiser interior.
    kappa = math.exp(x[0])
    theta = math.exp(x[1])
    sigma_v = math.exp(x[2])
    rho = math.tanh(x[3])
    v0 = math.exp(x[4])
    return HestonParams(kappa=kappa, theta=theta, sigma_v=sigma_v, rho=rho, v0=v0)


def _x_from_params(p: HestonParams) -> np.ndarray:
    return np.array([
        math.log(p.kappa),
        math.log(p.theta),
        math.log(p.sigma_v),
        math.atanh(np.clip(p.rho, -0.999, 0.999)),
        math.log(p.v0),
    ])


def calibrate_heston(
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    market_prices: np.ndarray,
    q: float = 0.0,
    initial_guess: HestonParams | None = None,
) -> CalibrationResult:
    """Fit Heston parameters to a single-maturity smile by least squares.

    Residuals are vega-weighted price errors; minimising them is equivalent
    (to first order) to minimising implied-vol errors.
    """
    strikes = np.asarray(strikes, dtype=float)
    market_prices = np.asarray(market_prices, dtype=float)
    if strikes.shape != market_prices.shape:
        raise ValueError("strikes and market_prices must have the same shape")

    # Compute market IVs and vegas for weighting (use a flat 20% prior vol for vega).
    from black_scholes import implied_volatility
    market_iv = np.array([
        implied_volatility(p, S=S, K=k, T=T, r=r, q=q, option_type="call")
        for p, k in zip(market_prices, strikes)
    ])
    weights = np.array([
        1.0 / max(vega(OptionContract(S=S, K=k, T=T, r=r, sigma=iv if iv > 0 else 0.2, q=q)), 1e-4)
        for k, iv in zip(strikes, market_iv)
    ])

    if initial_guess is None:
        v0_guess = float(np.mean(market_iv) ** 2) if np.all(np.isfinite(market_iv)) else 0.04
        initial_guess = HestonParams(
            kappa=2.0, theta=v0_guess, sigma_v=0.5, rho=-0.5, v0=v0_guess,
        )

    x0 = _x_from_params(initial_guess)

    def residuals(x: np.ndarray) -> np.ndarray:
        try:
            p = _params_from_x(x)
            model = np.array([
                heston_price(S, K, T, r, q, p, "call") for K in strikes
            ])
        except (ValueError, FloatingPointError):
            return np.full_like(strikes, 1e6)
        return weights * (model - market_prices)

    sol = least_squares(residuals, x0, method="lm", max_nfev=500)

    fitted = _params_from_x(sol.x)
    fitted_prices = np.array([heston_price(S, K, T, r, q, fitted, "call") for K in strikes])
    fitted_iv = np.array([
        implied_volatility(p, S=S, K=k, T=T, r=r, q=q, option_type="call")
        for p, k in zip(fitted_prices, strikes)
    ])

    rmse_price = float(np.sqrt(np.mean((fitted_prices - market_prices) ** 2)))
    rmse_iv = float(np.sqrt(np.nanmean((fitted_iv - market_iv) ** 2)))

    return CalibrationResult(
        params=fitted,
        rmse_price=rmse_price,
        rmse_iv=rmse_iv,
        market_iv=market_iv,
        fitted_iv=fitted_iv,
        n_iterations=int(sol.nfev),
        success=bool(sol.success),
        message=str(sol.message),
    )

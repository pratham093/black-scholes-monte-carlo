"""
Black-Scholes-Merton analytical option pricing and Greeks.

Pricing follows the standard BSM formula for European options on a
non-dividend-paying stock (extendable via continuous dividend yield q).

Notation:
    S : spot price of the underlying
    K : strike price
    T : time to expiry in years
    r : continuously-compounded risk-free rate
    sigma : annualised volatility of log returns
    q : continuous dividend yield (default 0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class OptionContract:
    S: float
    K: float
    T: float
    r: float
    sigma: float
    q: float = 0.0
    option_type: OptionType = "call"

    def __post_init__(self) -> None:
        if self.S <= 0 or self.K <= 0:
            raise ValueError("S and K must be positive")
        if self.T < 0:
            raise ValueError("T must be non-negative")
        if self.sigma < 0:
            raise ValueError("sigma must be non-negative")
        if self.option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float) -> tuple[float, float]:
    if T <= 0 or sigma <= 0:
        # Degenerate cases handled by callers; return NaNs to flag.
        return float("nan"), float("nan")
    vsqrt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vsqrt
    d2 = d1 - vsqrt
    return d1, d2


def price(opt: OptionContract) -> float:
    """Analytical Black-Scholes price for a European call or put."""
    S, K, T, r, sigma, q = opt.S, opt.K, opt.T, opt.r, opt.sigma, opt.q

    if T == 0 or sigma == 0:
        # At expiry (or zero vol) the option is worth its intrinsic value,
        # discounted appropriately for the zero-vol case.
        forward = S * math.exp(-q * T) - K * math.exp(-r * T)
        if opt.option_type == "call":
            return max(forward, 0.0)
        return max(-forward, 0.0)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if opt.option_type == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def delta(opt: OptionContract) -> float:
    S, K, T, r, sigma, q = opt.S, opt.K, opt.T, opt.r, opt.sigma, opt.q
    if T == 0:
        if opt.option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    if opt.option_type == "call":
        return math.exp(-q * T) * norm.cdf(d1)
    return -math.exp(-q * T) * norm.cdf(-d1)


def gamma(opt: OptionContract) -> float:
    S, K, T, r, sigma, q = opt.S, opt.K, opt.T, opt.r, opt.sigma, opt.q
    if T == 0 or sigma == 0:
        return 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return math.exp(-q * T) * norm.pdf(d1) / (S * sigma * math.sqrt(T))


def vega(opt: OptionContract) -> float:
    """Vega per 1.00 change in vol. Divide by 100 for per-volatility-point."""
    S, K, T, r, sigma, q = opt.S, opt.K, opt.T, opt.r, opt.sigma, opt.q
    if T == 0 or sigma == 0:
        return 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T)


def theta(opt: OptionContract) -> float:
    """Theta per year. Divide by 365 for per-calendar-day."""
    S, K, T, r, sigma, q = opt.S, opt.K, opt.T, opt.r, opt.sigma, opt.q
    if T == 0 or sigma == 0:
        return 0.0
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    first = -S * math.exp(-q * T) * norm.pdf(d1) * sigma / (2 * math.sqrt(T))
    if opt.option_type == "call":
        return first - r * K * math.exp(-r * T) * norm.cdf(d2) + q * S * math.exp(-q * T) * norm.cdf(d1)
    return first + r * K * math.exp(-r * T) * norm.cdf(-d2) - q * S * math.exp(-q * T) * norm.cdf(-d1)


def rho(opt: OptionContract) -> float:
    S, K, T, r, sigma, q = opt.S, opt.K, opt.T, opt.r, opt.sigma, opt.q
    if T == 0 or sigma == 0:
        return 0.0
    _, d2 = _d1_d2(S, K, T, r, sigma, q)
    if opt.option_type == "call":
        return K * T * math.exp(-r * T) * norm.cdf(d2)
    return -K * T * math.exp(-r * T) * norm.cdf(-d2)


def greeks(opt: OptionContract) -> dict[str, float]:
    """Return all Greeks in a single dict."""
    return {
        "price": price(opt),
        "delta": delta(opt),
        "gamma": gamma(opt),
        "vega": vega(opt),
        "theta": theta(opt),
        "rho": rho(opt),
    }


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: OptionType = "call",
    q: float = 0.0,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> float:
    """Newton-Raphson implied vol with a bisection fallback for robustness."""
    if market_price <= 0:
        return float("nan")

    # Reasonable starting guess (Brenner-Subrahmanyam approximation).
    sigma = max(1e-4, math.sqrt(2 * math.pi / T) * market_price / S)

    for _ in range(max_iter):
        opt = OptionContract(S, K, T, r, sigma, q, option_type)
        diff = price(opt) - market_price
        if abs(diff) < tol:
            return sigma
        v = vega(opt)
        if v < 1e-10:
            break
        sigma -= diff / v
        if sigma <= 0:
            sigma = 1e-4

    # Fallback: bisection on a wide bracket.
    low, high = 1e-6, 5.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        p = price(OptionContract(S, K, T, r, mid, q, option_type))
        if p > market_price:
            high = mid
        else:
            low = mid
        if high - low < tol:
            return mid
    return mid

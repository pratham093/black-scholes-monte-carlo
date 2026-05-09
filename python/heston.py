"""
Heston (1993) stochastic volatility model.

The Heston model lets volatility itself follow a mean-reverting square-root
process, capturing the implied-vol smile/skew that a flat-vol Black-Scholes
model cannot. Under the risk-neutral measure:

    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW_t^S
    dv_t = kappa (theta - v_t) dt + sigma_v sqrt(v_t) dW_t^v
    d<W^S, W^v>_t = rho dt

Parameters:
    kappa   : mean-reversion speed of variance
    theta   : long-run variance
    sigma_v : vol-of-vol
    rho     : correlation between spot and variance shocks (negative for equity skew)
    v0      : initial variance

Feller condition (positive variance with prob 1): 2 * kappa * theta > sigma_v^2.

This module provides:
    1. The risk-neutral characteristic function (Albrecher "little trap" form,
       which avoids the branch-cut discontinuities of Heston's original formula).
    2. A semi-analytic European call/put pricer via numerical integration of
       the characteristic function (Lewis / Carr-Madan style).
    3. A Monte Carlo pricer with full-truncation Euler discretisation,
       antithetic variates, and a Black-Scholes control variate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import quad

from black_scholes import OptionContract
from black_scholes import price as bs_price

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class HestonParams:
    kappa: float    # mean-reversion speed
    theta: float    # long-run variance
    sigma_v: float  # vol of vol
    rho: float      # correlation
    v0: float       # initial variance

    def __post_init__(self) -> None:
        if self.kappa <= 0:
            raise ValueError("kappa must be positive")
        if self.theta < 0:
            raise ValueError("theta must be non-negative")
        if self.sigma_v < 0:
            raise ValueError("sigma_v must be non-negative")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [-1, 1]")
        if self.v0 < 0:
            raise ValueError("v0 must be non-negative")

    @property
    def feller_satisfied(self) -> bool:
        return 2 * self.kappa * self.theta > self.sigma_v ** 2


def char_func(
    u: complex,
    T: float,
    S: float,
    r: float,
    q: float,
    p: HestonParams,
) -> complex:
    """Heston risk-neutral characteristic function E[exp(i u ln S_T)].

    Uses the Albrecher et al. (2007) "little trap" parameterisation:
    swap the sign convention on `d` so that the complex logarithm stays
    on the principal branch for all T. Equivalent in value to Heston's
    original formula but numerically stable.
    """
    kappa, theta, sigma, rho, v0 = p.kappa, p.theta, p.sigma_v, p.rho, p.v0
    sigma2 = sigma * sigma

    iu = 1j * u
    a = kappa - rho * sigma * iu
    d = np.sqrt(a * a + sigma2 * (iu + u * u))

    # "Little trap" form: g2 = (a - d) / (a + d)
    g2 = (a - d) / (a + d)
    exp_dT = np.exp(-d * T)

    C = (r - q) * iu * T + (kappa * theta / sigma2) * (
        (a - d) * T - 2.0 * np.log((1.0 - g2 * exp_dT) / (1.0 - g2))
    )
    D = ((a - d) / sigma2) * ((1.0 - exp_dT) / (1.0 - g2 * exp_dT))

    return np.exp(C + D * v0 + iu * math.log(S))


def heston_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    p: HestonParams,
    option_type: OptionType = "call",
) -> float:
    """European option price under Heston via Carr-Madan damped-call integral.

    For a damping factor alpha > 0 such that E[S_T^{1+alpha}] < infty,
        c(K) = exp(-alpha ln K) / pi * integral_0^inf Re[ exp(-i v ln K) psi(v) ] dv
    where
        psi(v) = exp(-rT) * phi(v - (alpha+1) i) / (alpha^2 + alpha - v^2 + i (2 alpha + 1) v).

    Puts are obtained via put-call parity.
    """
    if T <= 0:
        intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        return intrinsic

    alpha = 1.5  # standard Carr-Madan damping for equities
    log_K = math.log(K)

    def integrand(v: float) -> float:
        u = v - 1j * (alpha + 1.0)
        phi = char_func(u, T, S, r, q, p)
        denom = alpha * alpha + alpha - v * v + 1j * (2.0 * alpha + 1.0) * v
        psi = math.exp(-r * T) * phi / denom
        return float(np.real(np.exp(-1j * v * log_K) * psi))

    # The integrand decays super-exponentially in v; integrate to a finite cap
    # rather than infinity to avoid roundoff in the tail. The 100 cap is
    # well past where |integrand| < 1e-12 for typical equity-vol parameters.
    integral, _ = quad(integrand, 0.0, 100.0, limit=200, epsabs=1e-10, epsrel=1e-8)
    call = math.exp(-alpha * log_K) / math.pi * integral

    if option_type == "call":
        return call
    # put-call parity: C - P = S e^{-qT} - K e^{-rT}
    return call - S * math.exp(-q * T) + K * math.exp(-r * T)


def implied_vol_from_heston(
    S: float, K: float, T: float, r: float, q: float, p: HestonParams,
    option_type: OptionType = "call",
) -> float:
    """Convenience: price under Heston, then back out the BS implied vol."""
    from black_scholes import implied_volatility
    px = heston_price(S, K, T, r, q, p, option_type)
    return implied_volatility(px, S=S, K=K, T=T, r=r, option_type=option_type, q=q)


@dataclass
class HestonMCResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int
    n_steps: int
    used_control_variate: bool


def heston_mc_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    p: HestonParams,
    option_type: OptionType = "call",
    n_paths: int = 50_000,
    n_steps: int = 100,
    antithetic: bool = True,
    control_variate: bool = True,
    seed: int | None = None,
) -> HestonMCResult:
    """Monte Carlo price under Heston via full-truncation Euler.

    Full truncation (Lord, Koekkoek, van Dijk 2010) handles the variance
    process going negative due to discretisation: simulate the SDE in v_t
    but use max(v_t, 0) wherever a square root or drift coefficient is
    evaluated. It is biased but the bias is small for reasonable step sizes
    and it is robust under Feller-violating parameters.

    The control variate uses a Black-Scholes price computed under
    sigma = sqrt(v0) on the *same* spot-driving Brownian increments,
    leveraging the strong correlation between Heston and BS payoffs to
    reduce variance substantially with no bias.
    """
    if T <= 0:
        intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        return HestonMCResult(intrinsic, 0.0, intrinsic, intrinsic, n_paths, n_steps, control_variate)

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    sqrt_dt = math.sqrt(dt)

    if antithetic:
        half = n_paths // 2
        n_paths_eff = 2 * half
    else:
        half = 0
        n_paths_eff = n_paths

    # Correlated Brownian increments per step.
    # We accumulate the sum of dW^S to also build a parallel BS path with
    # the same spot Brownian for the control variate.
    log_S = np.full(n_paths_eff, math.log(S))
    v = np.full(n_paths_eff, p.v0)
    sum_dW_S = np.zeros(n_paths_eff)

    for _ in range(n_steps):
        if antithetic:
            z1_h = rng.standard_normal(half)
            z2_h = rng.standard_normal(half)
            z1 = np.concatenate([z1_h, -z1_h])
            z2 = np.concatenate([z2_h, -z2_h])
        else:
            z1 = rng.standard_normal(n_paths_eff)
            z2 = rng.standard_normal(n_paths_eff)

        # Correlate: dW^v = rho dW^S + sqrt(1-rho^2) dZ
        dW_S = z1 * sqrt_dt
        dW_v = (p.rho * z1 + math.sqrt(1.0 - p.rho * p.rho) * z2) * sqrt_dt
        sum_dW_S += dW_S

        v_pos = np.maximum(v, 0.0)
        sqrt_v = np.sqrt(v_pos)
        # Full truncation: drift evaluated at v_pos; v itself can go negative.
        v = v + p.kappa * (p.theta - v_pos) * dt + p.sigma_v * sqrt_v * dW_v
        log_S = log_S + (r - q - 0.5 * v_pos) * dt + sqrt_v * dW_S

    ST = np.exp(log_S)
    if option_type == "call":
        payoff = np.maximum(ST - K, 0.0)
    else:
        payoff = np.maximum(K - ST, 0.0)
    discount = math.exp(-r * T)
    discounted = discount * payoff

    if control_variate and p.v0 > 0:
        # Build a BS terminal price using the *same* sum_dW_S, with sigma = sqrt(v0).
        bs_sigma = math.sqrt(p.v0)
        ST_bs = S * np.exp((r - q - 0.5 * bs_sigma * bs_sigma) * T + bs_sigma * sum_dW_S)
        if option_type == "call":
            payoff_bs = np.maximum(ST_bs - K, 0.0)
        else:
            payoff_bs = np.maximum(K - ST_bs, 0.0)
        discounted_bs = discount * payoff_bs
        analytical_bs = bs_price(OptionContract(
            S=S, K=K, T=T, r=r, sigma=bs_sigma, q=q, option_type=option_type
        ))
        # Optimal coefficient beta = Cov(Y, X) / Var(X)
        cov = np.cov(discounted, discounted_bs, ddof=1)
        var_x = cov[1, 1]
        beta = cov[0, 1] / var_x if var_x > 0 else 0.0
        adjusted = discounted - beta * (discounted_bs - analytical_bs)
    else:
        adjusted = discounted

    if antithetic:
        # Antithetic pair means de-correlate the SE estimate.
        pair_means = 0.5 * (adjusted[:half] + adjusted[half:])
        mean = float(pair_means.mean())
        se = float(pair_means.std(ddof=1) / math.sqrt(half))
    else:
        mean = float(adjusted.mean())
        se = float(adjusted.std(ddof=1) / math.sqrt(n_paths_eff))

    return HestonMCResult(
        price=mean,
        std_error=se,
        ci_low=mean - 1.96 * se,
        ci_high=mean + 1.96 * se,
        n_paths=n_paths_eff,
        n_steps=n_steps,
        used_control_variate=control_variate,
    )

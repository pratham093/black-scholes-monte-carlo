"""
Monte Carlo option pricing using geometric Brownian motion.

The price of a European option under Black-Scholes is the discounted
risk-neutral expectation of the payoff. Under GBM the terminal stock
price has a closed-form distribution, so we sample it directly without
needing a full path simulation.

We also include antithetic variates as a simple variance reduction
technique, which roughly halves the standard error per simulation cost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from black_scholes import OptionContract


@dataclass
class MCResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int


def monte_carlo_price(
    opt: OptionContract,
    n_paths: int = 100_000,
    antithetic: bool = True,
    seed: int | None = None,
) -> MCResult:
    """Price a European option by sampling the terminal stock price.

    Returns price, standard error, and 95% confidence interval.
    """
    rng = np.random.default_rng(seed)

    if antithetic:
        half = n_paths // 2
        z_half = rng.standard_normal(half)
        z = np.concatenate([z_half, -z_half])
    else:
        z = rng.standard_normal(n_paths)

    drift = (opt.r - opt.q - 0.5 * opt.sigma ** 2) * opt.T
    diffusion = opt.sigma * math.sqrt(opt.T) * z
    ST = opt.S * np.exp(drift + diffusion)

    if opt.option_type == "call":
        payoff = np.maximum(ST - opt.K, 0.0)
    else:
        payoff = np.maximum(opt.K - ST, 0.0)

    discount = math.exp(-opt.r * opt.T)
    discounted = discount * payoff

    price_est = float(discounted.mean())
    # When using antithetic variates, paired samples are negatively correlated;
    # the simple sample-std overstates the true SE. Use pair means instead.
    if antithetic:
        pair_means = 0.5 * (discounted[:half] + discounted[half:])
        se = float(pair_means.std(ddof=1) / math.sqrt(half))
    else:
        se = float(discounted.std(ddof=1) / math.sqrt(n_paths))

    return MCResult(
        price=price_est,
        std_error=se,
        ci_low=price_est - 1.96 * se,
        ci_high=price_est + 1.96 * se,
        n_paths=n_paths,
    )


def simulate_paths(
    opt: OptionContract,
    n_paths: int = 1_000,
    n_steps: int = 252,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate full GBM price paths. Returns array of shape (n_paths, n_steps + 1)."""
    rng = np.random.default_rng(seed)
    dt = opt.T / n_steps
    drift = (opt.r - opt.q - 0.5 * opt.sigma ** 2) * dt
    vol_step = opt.sigma * math.sqrt(dt)

    z = rng.standard_normal((n_paths, n_steps))
    log_returns = drift + vol_step * z
    log_paths = np.cumsum(log_returns, axis=1)
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = opt.S
    paths[:, 1:] = opt.S * np.exp(log_paths)
    return paths


def convergence_study(
    opt: OptionContract,
    path_counts: list[int] | None = None,
    seed: int = 42,
) -> list[tuple[int, MCResult]]:
    """Run MC at increasing sample sizes to demonstrate sqrt(N) convergence."""
    if path_counts is None:
        path_counts = [1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000]
    return [(n, monte_carlo_price(opt, n_paths=n, seed=seed)) for n in path_counts]

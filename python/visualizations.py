"""Plots for option payoffs, Greeks, MC paths, vol surface, and Heston smiles."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from black_scholes import OptionContract, greeks, price
from heston import HestonParams, heston_price, implied_vol_from_heston
from heston_calibration import calibrate_heston
from monte_carlo import simulate_paths

PLOT_DIR = Path(__file__).resolve().parent.parent / "plots"
PLOT_DIR.mkdir(exist_ok=True)


def _save(fig, name: str) -> Path:
    out = PLOT_DIR / name
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_payoff_diagrams(K: float = 100.0, premium_call: float = 10.0, premium_put: float = 8.0) -> Path:
    """Long call, long put, and a long straddle at expiry."""
    S = np.linspace(50, 150, 400)
    call_payoff = np.maximum(S - K, 0) - premium_call
    put_payoff = np.maximum(K - S, 0) - premium_put
    straddle = call_payoff + put_payoff

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, payoff, title in zip(
        axes,
        [call_payoff, put_payoff, straddle],
        [f"Long Call (K={K})", f"Long Put (K={K})", "Long Straddle"],
    ):
        ax.plot(S, payoff, linewidth=2)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.axvline(K, color="grey", linestyle="--", linewidth=0.8)
        ax.fill_between(S, payoff, 0, where=payoff > 0, alpha=0.2, color="green")
        ax.fill_between(S, payoff, 0, where=payoff < 0, alpha=0.2, color="red")
        ax.set_title(title)
        ax.set_xlabel("Underlying price at expiry")
        ax.set_ylabel("P&L")
        ax.grid(alpha=0.3)

    fig.suptitle("Option payoff diagrams at expiry", y=1.02, fontsize=13)
    return _save(fig, "payoff_diagrams.png")


def plot_greeks_vs_spot(K: float = 100.0, T: float = 0.5, r: float = 0.05, sigma: float = 0.25) -> Path:
    """How each Greek behaves as the spot moves through the strike."""
    spots = np.linspace(50, 150, 200)
    metrics = {"Price": [], "Delta": [], "Gamma": [], "Vega": [], "Theta": [], "Rho": []}

    for S in spots:
        for option_type in ("call", "put"):
            opt = OptionContract(S=S, K=K, T=T, r=r, sigma=sigma, option_type=option_type)
            g = greeks(opt)
            if option_type == "call":
                metrics["Price"].append(("call", S, g["price"]))
                metrics["Delta"].append(("call", S, g["delta"]))
                metrics["Gamma"].append(("call", S, g["gamma"]))
                metrics["Vega"].append(("call", S, g["vega"]))
                metrics["Theta"].append(("call", S, g["theta"]))
                metrics["Rho"].append(("call", S, g["rho"]))
            else:
                metrics["Price"].append(("put", S, g["price"]))
                metrics["Delta"].append(("put", S, g["delta"]))
                metrics["Gamma"].append(("put", S, g["gamma"]))
                metrics["Vega"].append(("put", S, g["vega"]))
                metrics["Theta"].append(("put", S, g["theta"]))
                metrics["Rho"].append(("put", S, g["rho"]))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (label, vals) in zip(axes.flat, metrics.items()):
        for option_type, color in (("call", "tab:blue"), ("put", "tab:red")):
            xs = [s for ot, s, _ in vals if ot == option_type]
            ys = [v for ot, _, v in vals if ot == option_type]
            ax.plot(xs, ys, label=option_type, color=color, linewidth=2)
        ax.axvline(K, color="grey", linestyle="--", linewidth=0.8)
        ax.set_title(label)
        ax.set_xlabel("Spot price")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(f"Black-Scholes Greeks vs spot  (K={K}, T={T}y, r={r}, sigma={sigma})", fontsize=13)
    fig.tight_layout()
    return _save(fig, "greeks_vs_spot.png")


def plot_monte_carlo_paths(
    S: float = 100.0,
    K: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
    sigma: float = 0.25,
    n_paths: int = 200,
    n_steps: int = 252,
) -> Path:
    """Sample GBM paths plus a histogram of terminal prices."""
    opt = OptionContract(S=S, K=K, T=T, r=r, sigma=sigma)
    paths = simulate_paths(opt, n_paths=n_paths, n_steps=n_steps, seed=7)
    t_grid = np.linspace(0, T, n_steps + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for path in paths:
        axes[0].plot(t_grid, path, linewidth=0.6, alpha=0.5)
    axes[0].axhline(K, color="black", linestyle="--", linewidth=1, label=f"K={K}")
    axes[0].set_title(f"Simulated GBM paths (n={n_paths})")
    axes[0].set_xlabel("Time (years)")
    axes[0].set_ylabel("Stock price")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    terminal = paths[:, -1]
    axes[1].hist(terminal, bins=40, edgecolor="white", alpha=0.85)
    axes[1].axvline(K, color="black", linestyle="--", linewidth=1, label=f"K={K}")
    axes[1].axvline(terminal.mean(), color="red", linestyle="-", linewidth=1, label=f"mean={terminal.mean():.1f}")
    axes[1].set_title("Distribution of terminal price")
    axes[1].set_xlabel("S(T)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"Monte Carlo simulation  (S0={S}, sigma={sigma}, T={T}y)", fontsize=13)
    fig.tight_layout()
    return _save(fig, "monte_carlo_paths.png")


def plot_volatility_surface(K: float = 100.0, r: float = 0.05) -> Path:
    """A flat-vol BS surface (call price vs spot and time-to-expiry).

    Real markets have a vol smile/skew that we don't model here; this surface
    is what BS *would* produce given a constant 25% vol, useful as a baseline.
    """
    spots = np.linspace(60, 140, 40)
    times = np.linspace(0.05, 2.0, 40)
    S_grid, T_grid = np.meshgrid(spots, times)
    P = np.zeros_like(S_grid)

    sigma = 0.25
    for i in range(S_grid.shape[0]):
        for j in range(S_grid.shape[1]):
            P[i, j] = price(OptionContract(S=S_grid[i, j], K=K, T=T_grid[i, j], r=r, sigma=sigma))

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(S_grid, T_grid, P, cmap="viridis", edgecolor="none", alpha=0.9)
    ax.set_xlabel("Spot price")
    ax.set_ylabel("Time to expiry (years)")
    ax.set_zlabel("Call price")
    ax.set_title(f"Black-Scholes call price surface  (K={K}, sigma={sigma}, r={r})")
    fig.colorbar(surf, shrink=0.55, aspect=12, label="Price")
    return _save(fig, "vol_surface.png")


def plot_implied_vol_smile(K: float = 100.0, T: float = 0.5, r: float = 0.05) -> Path:
    """A synthetic smile illustrating how IV varies by strike under a stylised skew."""
    from black_scholes import implied_volatility

    strikes = np.linspace(70, 130, 25)
    # Build synthetic market prices with a quadratic skew added to a flat 25% vol.
    S = K
    market_vols = 0.25 + 0.0008 * (strikes - K) ** 2 / K + 0.0015 * (K - strikes) / K
    market_vols = np.clip(market_vols, 0.05, 1.0)

    market_prices = [
        price(OptionContract(S=S, K=k, T=T, r=r, sigma=v)) for k, v in zip(strikes, market_vols)
    ]

    iv = [implied_volatility(p, S=S, K=k, T=T, r=r, option_type="call") for p, k in zip(market_prices, strikes)]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(strikes, np.array(market_vols) * 100, "o", label="Input vol", markersize=5)
    ax.plot(strikes, np.array(iv) * 100, "-", label="Recovered IV", linewidth=2)
    ax.axvline(K, color="grey", linestyle="--", linewidth=0.8, label="ATM")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title("Implied vol smile  (synthetic, recovered via Newton-Raphson)")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, "iv_smile.png")


def plot_heston_smile_vs_bsm(
    S: float = 100.0,
    T: float = 1.0,
    r: float = 0.05,
) -> Path:
    """Show how Heston produces a non-flat smile while BSM is flat by construction.

    We pick a Heston parameter set with negative correlation (typical for
    equity index options), price calls across a strike grid, then back out
    the BSM-implied vol. The result is the canonical equity skew shape.
    """
    p = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.7, v0=0.04)
    strikes = np.linspace(70, 130, 25)
    iv = np.array([
        implied_vol_from_heston(S, K, T, r, 0.0, p, "call") for K in strikes
    ])
    bsm_flat = math.sqrt(p.v0)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(strikes, iv * 100, "-o", label="Heston-implied IV", linewidth=2, markersize=4)
    ax.axhline(bsm_flat * 100, color="grey", linestyle="--", linewidth=1.2, label=f"BSM (flat at {bsm_flat*100:.1f}%)")
    ax.axvline(S, color="black", linestyle=":", linewidth=0.8, label="ATM")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title(
        f"Heston smile vs BSM flat-vol  "
        f"(kappa={p.kappa}, theta={p.theta}, sigma_v={p.sigma_v}, rho={p.rho}, v0={p.v0})"
    )
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, "heston_smile.png")


def plot_heston_calibration(
    S: float = 100.0,
    T: float = 0.5,
    r: float = 0.05,
) -> Path:
    """Demonstrate end-to-end calibration: synthetic market smile -> fitted Heston.

    We build a 'market' by perturbing a true Heston smile with small Gaussian
    noise in IV space, then run least-squares calibration starting from a
    biased initial guess. The fitted curve should track the noisy market
    quotes closely.
    """
    from black_scholes import implied_volatility
    rng = np.random.default_rng(0)

    # 1. Build a noisy synthetic market.
    true = HestonParams(kappa=2.5, theta=0.045, sigma_v=0.6, rho=-0.65, v0=0.035)
    strikes = np.linspace(80, 120, 13)
    true_prices = np.array([heston_price(S, K, T, r, 0.0, true, "call") for K in strikes])
    true_iv = np.array([
        implied_volatility(p, S=S, K=k, T=T, r=r, option_type="call")
        for p, k in zip(true_prices, strikes)
    ])
    iv_noise = rng.normal(0.0, 0.005, size=strikes.shape)  # ~50 bps of vol noise
    market_iv = true_iv + iv_noise
    market_prices = np.array([
        price(OptionContract(S=S, K=k, T=T, r=r, sigma=v, option_type="call"))
        for k, v in zip(strikes, market_iv)
    ])

    # 2. Calibrate from a biased starting point.
    guess = HestonParams(kappa=1.0, theta=0.06, sigma_v=0.3, rho=-0.3, v0=0.05)
    res = calibrate_heston(S, strikes, T, r, market_prices, initial_guess=guess)

    # 3. Plot market vs fitted IV smile.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(strikes, market_iv * 100, "o", label="Market IV (noisy)", markersize=7, color="tab:red")
    fine = np.linspace(strikes.min(), strikes.max(), 100)
    fitted_curve = np.array([
        implied_vol_from_heston(S, k, T, r, 0.0, res.params, "call") for k in fine
    ])
    ax.plot(fine, fitted_curve * 100, "-", label="Calibrated Heston", linewidth=2, color="tab:blue")
    ax.axvline(S, color="black", linestyle=":", linewidth=0.8, alpha=0.6)

    txt = (
        f"Calibrated:  kappa={res.params.kappa:.3f}, theta={res.params.theta:.4f}, "
        f"sigma_v={res.params.sigma_v:.3f}, rho={res.params.rho:.3f}, v0={res.params.v0:.4f}\n"
        f"RMSE (IV): {res.rmse_iv*1e4:.1f} bps    RMSE (price): {res.rmse_price:.4f}"
    )
    ax.text(0.02, 0.02, txt, transform=ax.transAxes, fontsize=9,
            family="monospace", verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85))

    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title(f"Heston calibration to a (noisy) synthetic smile  (S={S}, T={T}y, r={r})")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    return _save(fig, "heston_calibration.png")


def make_all_plots() -> list[Path]:
    paths = [
        plot_payoff_diagrams(),
        plot_greeks_vs_spot(),
        plot_monte_carlo_paths(),
        plot_volatility_surface(),
        plot_implied_vol_smile(),
        plot_heston_smile_vs_bsm(),
        plot_heston_calibration(),
    ]
    return paths


if __name__ == "__main__":
    outs = make_all_plots()
    for p in outs:
        print(f"saved {p}")

"""End-to-end demo: prices, Greeks, MC convergence, and a put-call parity check."""

from __future__ import annotations

import math
import time

import numpy as np

from black_scholes import OptionContract, greeks, price
from heston import HestonParams, heston_mc_price, heston_price, implied_vol_from_heston
from heston_calibration import calibrate_heston
from monte_carlo import convergence_study, monte_carlo_price


def banner(text: str) -> None:
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)


def demo_pricing_and_greeks() -> None:
    banner("Black-Scholes prices and Greeks (ATM, T=1y, sigma=20%, r=5%)")
    base = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20)

    call = OptionContract(**base, option_type="call")
    put = OptionContract(**base, option_type="put")

    for label, opt in (("Call", call), ("Put", put)):
        g = greeks(opt)
        print(f"\n{label}")
        print(f"  price : {g['price']:>10.4f}")
        print(f"  delta : {g['delta']:>10.4f}")
        print(f"  gamma : {g['gamma']:>10.4f}")
        print(f"  vega  : {g['vega']:>10.4f}    (per 1.00 vol; /100 for per-vol-pt: {g['vega']/100:.4f})")
        print(f"  theta : {g['theta']:>10.4f}    (per year; /365 for per-day: {g['theta']/365:.4f})")
        print(f"  rho   : {g['rho']:>10.4f}")


def demo_put_call_parity() -> None:
    banner("Put-call parity sanity check  (C - P = S - K * e^(-rT))")
    opt_c = OptionContract(S=100, K=100, T=1.0, r=0.05, sigma=0.20, option_type="call")
    opt_p = OptionContract(S=100, K=100, T=1.0, r=0.05, sigma=0.20, option_type="put")
    lhs = price(opt_c) - price(opt_p)
    rhs = opt_c.S - opt_c.K * math.exp(-opt_c.r * opt_c.T)
    print(f"  C - P = {lhs:.6f}")
    print(f"  S - K*exp(-rT) = {rhs:.6f}")
    print(f"  abs diff = {abs(lhs - rhs):.2e}")


def demo_analytical_vs_mc() -> None:
    banner("Analytical vs Monte Carlo  (call, S=100, K=100, T=1y, sigma=20%, r=5%)")
    opt = OptionContract(S=100, K=100, T=1.0, r=0.05, sigma=0.20, option_type="call")
    bs = price(opt)
    print(f"  Black-Scholes analytical price: {bs:.6f}")

    print("\n  Monte Carlo convergence (antithetic variates, seed=42):")
    print(f"  {'N paths':>10}  {'price':>10}  {'std err':>10}  {'95% CI':>22}  {'error':>10}  {'time (s)':>9}")
    for n in (1_000, 10_000, 100_000, 1_000_000):
        t0 = time.perf_counter()
        res = monte_carlo_price(opt, n_paths=n, seed=42)
        elapsed = time.perf_counter() - t0
        ci = f"[{res.ci_low:.4f}, {res.ci_high:.4f}]"
        err = abs(res.price - bs)
        print(f"  {n:>10,}  {res.price:>10.4f}  {res.std_error:>10.4f}  {ci:>22}  {err:>10.4f}  {elapsed:>9.3f}")


def demo_otm_and_itm() -> None:
    banner("Pricing across moneyness  (T=0.5y, sigma=25%, r=5%)")
    print(f"  {'K':>6}  {'moneyness':>10}  {'call':>10}  {'put':>10}  {'call delta':>11}  {'gamma':>9}")
    for K in (80, 90, 100, 110, 120):
        c = OptionContract(S=100, K=K, T=0.5, r=0.05, sigma=0.25, option_type="call")
        p = OptionContract(S=100, K=K, T=0.5, r=0.05, sigma=0.25, option_type="put")
        gc = greeks(c)
        moneyness = "ATM" if K == 100 else ("ITM" if K < 100 else "OTM")
        print(f"  {K:>6}  {moneyness:>10}  {price(c):>10.4f}  {price(p):>10.4f}  {gc['delta']:>11.4f}  {gc['gamma']:>9.4f}")


def demo_heston_smile() -> None:
    banner("Heston stochastic-vol smile  (kappa=2, theta=0.04, sigma_v=0.5, rho=-0.7, v0=0.04)")
    p = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.7, v0=0.04)
    S, T, r = 100.0, 1.0, 0.05
    print(f"  Heston-implied IV across strikes (S={S}, T={T}y, r={r}):")
    print(f"  {'K':>6}  {'price':>10}  {'Heston IV':>11}  {'BSM (flat)':>11}")
    for K in (80, 90, 100, 110, 120):
        px = heston_price(S, K, T, r, 0.0, p, "call")
        iv = implied_vol_from_heston(S, K, T, r, 0.0, p, "call")
        print(f"  {K:>6}  {px:>10.4f}  {iv*100:>10.2f}%  {math.sqrt(p.v0)*100:>10.2f}%")
    print("\n  Note the negative skew: rho < 0 makes low strikes pricier in IV terms,")
    print("  exactly the shape observed in equity index options. BSM is flat at sqrt(v0).")


def demo_heston_mc() -> None:
    banner("Heston MC vs semi-analytic  (control variate enabled)")
    p = HestonParams(kappa=2.0, theta=0.04, sigma_v=0.5, rho=-0.7, v0=0.04)
    S, K, T, r = 100.0, 100.0, 1.0, 0.05
    ana = heston_price(S, K, T, r, 0.0, p, "call")
    print(f"  Heston semi-analytic call price: {ana:.6f}\n")
    print(f"  {'N paths':>10}  {'price':>10}  {'std err':>10}  {'CI':>22}  {'time (s)':>9}")
    for n in (5_000, 20_000, 50_000, 200_000):
        t0 = time.perf_counter()
        res = heston_mc_price(S, K, T, r, 0.0, p, "call", n_paths=n, n_steps=100, seed=42)
        elapsed = time.perf_counter() - t0
        ci = f"[{res.ci_low:.4f}, {res.ci_high:.4f}]"
        print(f"  {n:>10,}  {res.price:>10.4f}  {res.std_error:>10.4f}  {ci:>22}  {elapsed:>9.3f}")


def demo_heston_calibration() -> None:
    banner("Heston calibration to a synthetic vol smile")
    true = HestonParams(kappa=2.5, theta=0.045, sigma_v=0.6, rho=-0.65, v0=0.035)
    S, T, r = 100.0, 0.5, 0.05
    strikes = np.linspace(80, 120, 9)
    market = np.array([heston_price(S, K, T, r, 0.0, true, "call") for K in strikes])

    guess = HestonParams(kappa=1.0, theta=0.06, sigma_v=0.3, rho=-0.3, v0=0.05)
    res = calibrate_heston(S, strikes, T, r, market, initial_guess=guess)

    print(f"  Calibration: success={res.success}, iters={res.n_iterations}")
    print(f"  RMSE in price : {res.rmse_price:.2e}")
    print(f"  RMSE in IV    : {res.rmse_iv*1e4:.2f} bps")
    print(f"\n  {'param':>8s}  {'true':>10s}  {'fitted':>10s}")
    for name in ("kappa", "theta", "sigma_v", "rho", "v0"):
        print(f"  {name:>8s}  {getattr(true, name):>10.4f}  {getattr(res.params, name):>10.4f}")


def main() -> None:
    demo_pricing_and_greeks()
    demo_put_call_parity()
    demo_analytical_vs_mc()
    demo_otm_and_itm()
    demo_heston_smile()
    demo_heston_mc()
    demo_heston_calibration()
    print()


if __name__ == "__main__":
    main()

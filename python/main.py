"""End-to-end demo: prices, Greeks, MC convergence, and a put-call parity check."""

from __future__ import annotations

import math
import time

from black_scholes import OptionContract, greeks, price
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


def main() -> None:
    demo_pricing_and_greeks()
    demo_put_call_parity()
    demo_analytical_vs_mc()
    demo_otm_and_itm()
    print()


if __name__ == "__main__":
    main()

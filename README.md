# black-scholes-monte-carlo

**European option pricing in Python and C++ — Black-Scholes, Monte Carlo, the Greeks, and Heston stochastic volatility with calibration.**

A clean, tested implementation of European option pricing under both
Black-Scholes-Merton (BSM) and the **Heston (1993) stochastic-volatility model**.
Includes all five Greeks, an implied-volatility solver, semi-analytic Heston
pricing via the characteristic function, Heston Monte Carlo with a
Black-Scholes control variate, **least-squares calibration to a market vol
smile**, payoff and Greeks visualisations, a 3D price surface, and a Python ↔
C++ benchmark.

```
black-scholes-monte-carlo/
├── python/                  # Python implementation (numpy + scipy)
│   ├── black_scholes.py     # BSM pricing, Greeks, implied vol
│   ├── monte_carlo.py       # MC pricing with antithetic variates
│   ├── heston.py            # Heston char. function, semi-analytic + MC pricing
│   ├── heston_calibration.py# least-squares calibration to a market smile
│   ├── visualizations.py    # all plots → plots/*.png
│   └── main.py              # end-to-end demo
├── cpp/                    # C++17 implementation, header-only
│   ├── black_scholes.hpp   # pricing + Greeks
│   ├── monte_carlo.hpp     # MC pricing
│   ├── main.cpp            # demo program
│   └── Makefile
├── tests/                  # pytest sanity tests
├── plots/                  # generated PNGs (committed for the README)
└── requirements.txt
```

---

## Quick start

### Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the end-to-end demo (prices, Greeks, MC convergence, parity check)
python python/main.py

# Generate all plots into plots/
python python/visualizations.py

# Run the test suite
pytest tests/ -v
```

### C++

```bash
cd cpp
make           # builds bin/bs_mc with -O3
make run       # runs the demo
```

No third-party dependencies — uses only the C++17 standard library.

---

## What's implemented

### Black-Scholes pricing
For a European option with spot `S`, strike `K`, time-to-expiry `T`, risk-free
rate `r`, volatility `σ`, and dividend yield `q`:

```
d₁ = [ln(S/K) + (r − q + ½σ²)T] / (σ√T)
d₂ = d₁ − σ√T

Call = S·e^(−qT)·N(d₁) − K·e^(−rT)·N(d₂)
Put  = K·e^(−rT)·N(−d₂) − S·e^(−qT)·N(−d₁)
```

### The Greeks
All five sensitivities, derived analytically:

| Greek | Measures | Call value at ATM, T=1y, σ=20%, r=5% |
|---|---|---|
| **Delta** | ∂V/∂S — directional sensitivity | 0.6368 |
| **Gamma** | ∂²V/∂S² — convexity / delta drift | 0.0188 |
| **Vega**  | ∂V/∂σ — vol sensitivity | 37.52 (per 1.00 vol) |
| **Theta** | −∂V/∂t — time decay | −6.41 (per year) |
| **Rho**   | ∂V/∂r — rate sensitivity | 53.23 |

### Monte Carlo
Risk-neutral terminal-price sampling under geometric Brownian motion:

```
S_T = S₀ · exp((r − q − ½σ²)T + σ√T · Z)
V   = e^(−rT) · E[payoff(S_T)]
```

We sample the terminal distribution directly (no path stepping required for
European payoffs) and use **antithetic variates** to halve the standard error
per simulation cost. Both implementations report price, standard error, and a
95% confidence interval.

### Implied volatility
Newton-Raphson on `price(σ) − market_price` using analytical vega, with a
bisection fallback for robustness when Newton stalls (e.g. far OTM).

### Heston stochastic volatility
The Heston (1993) model lets variance itself follow a mean-reverting CIR process,
producing the implied-vol smile/skew that flat-vol BSM cannot:

```
dS_t = (r − q) S_t dt + √v_t · S_t · dW_t^S
dv_t = κ (θ − v_t) dt + σ_v · √v_t · dW_t^v
d⟨W^S, W^v⟩_t = ρ dt
```

| Parameter | Meaning |
|---|---|
| `κ` (kappa) | speed of variance mean reversion |
| `θ` (theta) | long-run variance |
| `σ_v` (sigma_v) | vol of vol |
| `ρ` (rho) | correlation between spot and vol shocks (negative → equity skew) |
| `v_0` | initial variance |

**Pricing.** Two routes implemented, cross-checked against each other:

1. **Semi-analytic via the characteristic function** — Albrecher *et al.* (2007)
   "little trap" form to avoid branch-cut discontinuities, integrated with a
   Carr-Madan damped-call transform. Single `scipy.integrate.quad` per
   strike — fast enough for calibration loops.
2. **Monte Carlo via full-truncation Euler** — Lord, Koekkoek & van Dijk (2010)
   scheme to handle the variance process going negative under discretisation,
   plus antithetic variates and a **Black-Scholes control variate** that
   reuses the spot Brownian to give ~40% SE reduction at typical equity
   parameters and >1000× reduction in the BSM limit.

**Calibration.** `heston_calibration.calibrate_heston` fits
(`κ, θ, σ_v, ρ, v_0`) to a market smile by **vega-weighted least squares**
on call prices. The optimiser runs in unconstrained transformed space
(`log` for positive params, `tanh` for `ρ ∈ (−1, 1)`) so the iterates stay
interior. On synthetic data it recovers the true parameters to machine
precision; on noisy quotes it fits within ~30 bps RMSE in IV space.

---

## Sample output

### Python demo (`python/main.py`)

```
Black-Scholes prices and Greeks (ATM, T=1y, sigma=20%, r=5%)

Call
  price :    10.4506      delta :     0.6368      gamma :     0.0188
  vega  :    37.5240      theta :    -6.4140      rho   :    53.2325

Put
  price :     5.5735      delta :    -0.3632      gamma :     0.0188

Put-call parity sanity check  (C - P = S - K * e^(-rT))
  C - P = 4.877058
  abs diff = 0.00e+00

Analytical vs Monte Carlo  (call, ATM, T=1y)
  Black-Scholes analytical price: 10.450584

     N paths       price     std err                  95% CI       error
       1,000     10.0004      0.3136       [9.3857, 10.6151]      0.4502
      10,000     10.4101      0.1049      [10.2045, 10.6156]      0.0405
     100,000     10.4673      0.0331      [10.4025, 10.5321]      0.0167
   1,000,000     10.4565      0.0104      [10.4361, 10.4770]      0.0060
```

The √N convergence of the standard error is visible: a 1000× increase in
sample count gives a ~32× reduction in standard error.

### C++ demo (`cpp/bin/bs_mc`)

Identical price/Greek output to the Python version (matches to 6+ decimals)
and runs the same MC convergence study at up to 10M paths. The textbook
Hull values are reproduced exactly: call 10.4506, put 5.5735, put-call
parity holding to ~1e-14.

---

## Visualisations

All plots are generated by `python/visualizations.py` and saved to `plots/`.

### Payoff diagrams at expiry
![payoffs](plots/payoff_diagrams.png)

Long call, long put, and a long straddle (call + put at the same strike). The
straddle pays off whenever the underlying moves *enough in either direction*
to recover the combined premium — a classic volatility play.

### Greeks vs spot price
![greeks](plots/greeks_vs_spot.png)

How each Greek behaves as the spot moves through the strike. Notable:
- **Delta** is bounded in `[0, 1]` for calls and `[−1, 0]` for puts.
- **Gamma** and **Vega** both peak ATM and decay either side.
- **Theta** is most negative ATM (this is where time decay bites hardest).

### Monte Carlo simulation
![mc](plots/monte_carlo_paths.png)

200 sampled GBM paths plus the histogram of terminal prices, showing the
log-normal distribution that the Black-Scholes formula integrates over.

### Black-Scholes price surface
![surface](plots/vol_surface.png)

A 3D surface of call price as a function of spot and time-to-expiry at
constant 25% vol. *Note:* this is a BSM **price surface**, not an
implied-vol surface — under BSM volatility is a model parameter and would
be flat by construction.

### Implied volatility recovery
![smile](plots/iv_smile.png)

A synthetic vol smile (input vols vary by strike), priced under BSM, and then
the implied vol is recovered from those prices via Newton-Raphson. The
recovered curve overlays the input exactly, demonstrating that the IV solver
is correct.

### Heston smile vs BSM flat vol
![heston_smile](plots/heston_smile.png)

Calls priced under Heston (κ=2, θ=0.04, σ_v=0.5, ρ=−0.7, v₀=0.04) at strikes
70–130, then BSM-implied vol backed out from each price. The result is a
clean negative-skew smile that BSM, by construction, cannot produce — its
implied vol is flat at √v₀ regardless of strike.

### Heston calibration to a noisy synthetic market
![heston_calibration](plots/heston_calibration.png)

End-to-end calibration: a "market" is built by perturbing a true Heston smile
with ~50 bps of noise in IV space, then `calibrate_heston` is run starting
from a deliberately biased initial guess. The fitted curve hugs the noisy
quotes within ~30 bps RMSE — the same workflow used on real desks to mark
exotic books to a vanilla smile.

---

## Verification

`tests/` runs sixteen checks across BSM and Heston:

**BSM (`tests/test_black_scholes.py`)**
1. ATM call price matches Hull textbook value (10.4506) to 1e-3
2. ATM put price matches Hull textbook value (5.5735) to 1e-3
3. Put-call parity holds to 1e-9
4. Analytical Delta matches central finite-difference
5. Analytical Gamma matches central finite-difference
6. Analytical Vega  matches central finite-difference
7. Analytical Theta matches central finite-difference
8. Monte Carlo estimate is within 3 standard errors of analytical price (and the analytical value falls inside the 95% CI)
9. Implied vol round-trip recovers the input vol to 1e-6
10. T=0 option is worth its intrinsic value `max(S−K, 0)` / `max(K−S, 0)`

**Heston (`tests/test_heston.py`)**

11. Heston with `σ_v → 0` and `v_0 = σ²` reduces to BSM
12. Put-call parity holds under Heston
13. Negative `ρ` produces a negative-skew smile (low strikes → higher IV)
14. Heston MC estimate falls within 3 SE of the semi-analytic price
15. Black-Scholes control variate strictly reduces MC standard error
16. Calibration round-trip on synthetic data recovers true parameters

Run with `pytest tests/ -v`.

---

## Performance

Both implementations price 10 million MC paths in well under a second:

| Implementation | 10M paths, antithetic | Notes |
|---|---|---|
| C++17 (`-O3`, scalar loop) | ~0.14s | `std::mt19937_64` + `std::normal_distribution` |
| Python (NumPy vectorized) | ~0.15s | calls into BLAS-backed numpy |

Vectorized NumPy is competitive with naive scalar C++ here because the inner
loop is a handful of vector ops over a 10M-element array — NumPy hands those
to optimised SIMD kernels. To clearly beat NumPy, the C++ side would need
batched RNG (e.g. PCG/SFC) and SIMD math, or thread-level parallelism.

---

## What this is and isn't

**Is:** a clean, correct, tested teaching implementation that demonstrates
quant fundamentals — analytical pricing, the Greeks, MC simulation, and the
relationship between them.

**Isn't:** a production pricing system. A real one would add American/exotic
payoffs, joint calibration across the full term structure (here we calibrate
a single expiry), local-vol and SABR models alongside Heston, discrete
dividend handling, exchange calendars, robust PDE solvers, and proper market
data infrastructure.

---

## References

- Hull, J. *Options, Futures, and Other Derivatives* (textbook benchmark values).
- Black & Scholes (1973), *The Pricing of Options and Corporate Liabilities*.
- Merton (1973), *Theory of Rational Option Pricing* (continuous-dividend extension).
- Glasserman, P. *Monte Carlo Methods in Financial Engineering* (variance reduction).
- Heston, S. (1993), *A Closed-Form Solution for Options with Stochastic Volatility*.
- Albrecher, Mayer, Schoutens & Tistaert (2007), *The Little Heston Trap* (numerically stable characteristic-function form).
- Carr, P. & Madan, D. (1999), *Option Valuation Using the Fast Fourier Transform* (damped-call pricing transform).
- Lord, Koekkoek & van Dijk (2010), *A Comparison of Biased Simulation Schemes for Stochastic Volatility Models* (full-truncation Euler).

// Demo: prices, Greeks, MC convergence and a Python-vs-C++ benchmark hook.
//
// Build:    make
// Run:      ./bin/options_pricer

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "black_scholes.hpp"
#include "monte_carlo.hpp"

using bs::Option;
using bs::OptionType;

static void banner(const std::string& s) {
    std::cout << "\n" << std::string(72, '=') << "\n" << s << "\n" << std::string(72, '=') << "\n";
}

static void demo_pricing_and_greeks() {
    banner("Black-Scholes prices and Greeks  (ATM, T=1y, sigma=20%, r=5%)");
    Option call(100.0, 100.0, 1.0, 0.05, 0.20, OptionType::Call);
    Option put (100.0, 100.0, 1.0, 0.05, 0.20, OptionType::Put);

    auto print = [](const std::string& label, const Option& o) {
        std::cout << "\n" << label << "\n"
                  << std::fixed << std::setprecision(4)
                  << "  price : " << std::setw(10) << bs::price(o)  << "\n"
                  << "  delta : " << std::setw(10) << bs::delta(o)  << "\n"
                  << "  gamma : " << std::setw(10) << bs::gamma_(o) << "\n"
                  << "  vega  : " << std::setw(10) << bs::vega(o)   << "  (per 1.00 vol)\n"
                  << "  theta : " << std::setw(10) << bs::theta(o)  << "  (per year)\n"
                  << "  rho   : " << std::setw(10) << bs::rho(o)    << "\n";
    };
    print("Call", call);
    print("Put",  put);
}

static void demo_put_call_parity() {
    banner("Put-call parity sanity check");
    Option c(100.0, 100.0, 1.0, 0.05, 0.20, OptionType::Call);
    Option p(100.0, 100.0, 1.0, 0.05, 0.20, OptionType::Put);
    double lhs = bs::price(c) - bs::price(p);
    double rhs = c.S - c.K * std::exp(-c.r * c.T);
    std::cout << std::fixed << std::setprecision(6)
              << "  C - P            = " << lhs << "\n"
              << "  S - K*exp(-rT)   = " << rhs << "\n"
              << "  abs diff         = " << std::scientific << std::abs(lhs - rhs) << "\n";
}

static void demo_mc_convergence() {
    banner("Analytical vs Monte Carlo  (call, S=K=100, T=1y, sigma=20%, r=5%)");
    Option opt(100.0, 100.0, 1.0, 0.05, 0.20, OptionType::Call);
    double bs_price = bs::price(opt);
    std::cout << std::fixed << std::setprecision(6)
              << "  Black-Scholes analytical price: " << bs_price << "\n\n"
              << "  " << std::setw(10) << "N paths"
              <<        std::setw(12) << "price"
              <<        std::setw(12) << "std err"
              <<        std::setw(28) << "95% CI"
              <<        std::setw(12) << "abs error"
              <<        std::setw(12) << "time (s)" << "\n";

    for (long long n : {1000LL, 10000LL, 100000LL, 1000000LL, 10000000LL}) {
        auto t0 = std::chrono::steady_clock::now();
        auto res = mc::price_option(opt, n, true, 42);
        auto t1 = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();
        std::ostringstream ci;
        ci << "[" << std::fixed << std::setprecision(4)
           << res.ci_low << ", " << res.ci_high << "]";
        std::cout << "  " << std::setw(10) << n
                  << std::setw(12) << std::fixed << std::setprecision(4) << res.price
                  << std::setw(12) << res.std_error
                  << std::setw(28) << ci.str()
                  << std::setw(12) << std::abs(res.price - bs_price)
                  << std::setw(12) << std::setprecision(3) << secs << "\n";
    }
}

static void demo_moneyness() {
    banner("Pricing across moneyness  (T=0.5y, sigma=25%, r=5%)");
    std::cout << "  " << std::setw(6)  << "K"
              <<        std::setw(12) << "moneyness"
              <<        std::setw(12) << "call"
              <<        std::setw(12) << "put"
              <<        std::setw(12) << "call delta"
              <<        std::setw(12) << "gamma" << "\n";
    for (double K : {80.0, 90.0, 100.0, 110.0, 120.0}) {
        Option c(100.0, K, 0.5, 0.05, 0.25, OptionType::Call);
        Option p(100.0, K, 0.5, 0.05, 0.25, OptionType::Put);
        std::string m = (K == 100.0) ? "ATM" : (K < 100.0 ? "ITM" : "OTM");
        std::cout << "  " << std::setw(6) << K
                  << std::setw(12) << m
                  << std::setw(12) << std::fixed << std::setprecision(4) << bs::price(c)
                  << std::setw(12) << bs::price(p)
                  << std::setw(12) << bs::delta(c)
                  << std::setw(12) << bs::gamma_(c) << "\n";
    }
}

int main() {
    demo_pricing_and_greeks();
    demo_put_call_parity();
    demo_mc_convergence();
    demo_moneyness();
    std::cout << std::endl;
    return 0;
}

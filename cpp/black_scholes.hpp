#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

namespace bs {

enum class OptionType { Call, Put };

struct Option {
    double S;       // spot
    double K;       // strike
    double T;       // years to expiry
    double r;       // risk-free rate
    double sigma;   // volatility
    double q;       // continuous dividend yield
    OptionType type;

    Option(double S_, double K_, double T_, double r_, double sigma_,
           OptionType type_ = OptionType::Call, double q_ = 0.0)
        : S(S_), K(K_), T(T_), r(r_), sigma(sigma_), q(q_), type(type_) {
        if (S <= 0 || K <= 0) throw std::invalid_argument("S and K must be positive");
        if (T < 0) throw std::invalid_argument("T must be non-negative");
        if (sigma < 0) throw std::invalid_argument("sigma must be non-negative");
    }
};

// Standard normal CDF using std::erfc (avoids boost dependency).
inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x * M_SQRT1_2);
}

// Standard normal PDF.
inline double norm_pdf(double x) {
    static const double inv_sqrt_2pi = 0.3989422804014327;
    return inv_sqrt_2pi * std::exp(-0.5 * x * x);
}

struct D1D2 {
    double d1;
    double d2;
};

inline D1D2 d1d2(const Option& o) {
    if (o.T <= 0 || o.sigma <= 0) {
        return {std::nan(""), std::nan("")};
    }
    double vsqrt = o.sigma * std::sqrt(o.T);
    double d1 = (std::log(o.S / o.K) + (o.r - o.q + 0.5 * o.sigma * o.sigma) * o.T) / vsqrt;
    return {d1, d1 - vsqrt};
}

inline double price(const Option& o) {
    if (o.T == 0.0 || o.sigma == 0.0) {
        double fwd = o.S * std::exp(-o.q * o.T) - o.K * std::exp(-o.r * o.T);
        return o.type == OptionType::Call ? std::max(fwd, 0.0) : std::max(-fwd, 0.0);
    }
    auto [d1, d2] = d1d2(o);
    if (o.type == OptionType::Call) {
        return o.S * std::exp(-o.q * o.T) * norm_cdf(d1)
             - o.K * std::exp(-o.r * o.T) * norm_cdf(d2);
    }
    return o.K * std::exp(-o.r * o.T) * norm_cdf(-d2)
         - o.S * std::exp(-o.q * o.T) * norm_cdf(-d1);
}

inline double delta(const Option& o) {
    if (o.T == 0.0) {
        if (o.type == OptionType::Call) return o.S > o.K ? 1.0 : 0.0;
        return o.S < o.K ? -1.0 : 0.0;
    }
    auto [d1, _] = d1d2(o);
    if (o.type == OptionType::Call) return std::exp(-o.q * o.T) * norm_cdf(d1);
    return -std::exp(-o.q * o.T) * norm_cdf(-d1);
}

inline double gamma_(const Option& o) {
    if (o.T == 0.0 || o.sigma == 0.0) return 0.0;
    auto [d1, _] = d1d2(o);
    return std::exp(-o.q * o.T) * norm_pdf(d1) / (o.S * o.sigma * std::sqrt(o.T));
}

inline double vega(const Option& o) {
    if (o.T == 0.0 || o.sigma == 0.0) return 0.0;
    auto [d1, _] = d1d2(o);
    return o.S * std::exp(-o.q * o.T) * norm_pdf(d1) * std::sqrt(o.T);
}

inline double theta(const Option& o) {
    if (o.T == 0.0 || o.sigma == 0.0) return 0.0;
    auto [d1, d2] = d1d2(o);
    double first = -o.S * std::exp(-o.q * o.T) * norm_pdf(d1) * o.sigma / (2.0 * std::sqrt(o.T));
    if (o.type == OptionType::Call) {
        return first
            - o.r * o.K * std::exp(-o.r * o.T) * norm_cdf(d2)
            + o.q * o.S * std::exp(-o.q * o.T) * norm_cdf(d1);
    }
    return first
        + o.r * o.K * std::exp(-o.r * o.T) * norm_cdf(-d2)
        - o.q * o.S * std::exp(-o.q * o.T) * norm_cdf(-d1);
}

inline double rho(const Option& o) {
    if (o.T == 0.0 || o.sigma == 0.0) return 0.0;
    auto [_, d2] = d1d2(o);
    if (o.type == OptionType::Call) {
        return o.K * o.T * std::exp(-o.r * o.T) * norm_cdf(d2);
    }
    return -o.K * o.T * std::exp(-o.r * o.T) * norm_cdf(-d2);
}

}  // namespace bs

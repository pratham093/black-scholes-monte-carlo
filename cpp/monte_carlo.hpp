#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "black_scholes.hpp"

namespace mc {

struct MCResult {
    double price;
    double std_error;
    double ci_low;
    double ci_high;
    long long n_paths;
};

inline MCResult price_option(const bs::Option& o,
                             long long n_paths = 100000,
                             bool antithetic = true,
                             unsigned int seed = 42) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> z(0.0, 1.0);

    double drift = (o.r - o.q - 0.5 * o.sigma * o.sigma) * o.T;
    double vol = o.sigma * std::sqrt(o.T);
    double discount = std::exp(-o.r * o.T);

    long long pairs = antithetic ? n_paths / 2 : 0;
    long long count = antithetic ? pairs * 2 : n_paths;

    std::vector<double> samples;
    samples.reserve(antithetic ? static_cast<size_t>(pairs) : static_cast<size_t>(count));

    auto payoff = [&](double zi) {
        double ST = o.S * std::exp(drift + vol * zi);
        if (o.type == bs::OptionType::Call) return std::max(ST - o.K, 0.0);
        return std::max(o.K - ST, 0.0);
    };

    double sum = 0.0;
    if (antithetic) {
        for (long long i = 0; i < pairs; ++i) {
            double zi = z(rng);
            double pair_mean = 0.5 * (payoff(zi) + payoff(-zi));
            samples.push_back(discount * pair_mean);
            sum += discount * pair_mean;
        }
    } else {
        for (long long i = 0; i < n_paths; ++i) {
            double zi = z(rng);
            double v = discount * payoff(zi);
            samples.push_back(v);
            sum += v;
        }
    }

    double mean = sum / static_cast<double>(samples.size());
    double sse = 0.0;
    for (double v : samples) {
        double d = v - mean;
        sse += d * d;
    }
    double var = sse / static_cast<double>(samples.size() - 1);
    double se = std::sqrt(var / static_cast<double>(samples.size()));

    return {mean, se, mean - 1.96 * se, mean + 1.96 * se, count};
}

}  // namespace mc

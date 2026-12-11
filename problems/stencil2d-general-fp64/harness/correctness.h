#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

// C++ port of HpcKernelBench's stencil max_scaled_err gate. See CORRECTNESS.md.
namespace correctness {
constexpr double tolerance = 1e-5;
constexpr double denominator_floor = 1e-300;

struct Metrics {
    double max_scaled_err = 0;
    double max_pointwise_rel_err = 0;
    double max_abs_err = 0;
    double l2_rel_err = 0;
    bool passed() const { return max_scaled_err <= tolerance; }
};

inline Metrics measure(const std::vector<double>& out, const std::vector<double>& ref,
                       const std::vector<double>& scale) {
    if (out.size() != ref.size() || scale.size() != ref.size())
        throw std::runtime_error("correctness array size mismatch");
    Metrics m;
    double squared_error = 0, squared_reference = 0;
    for (size_t k=0; k<ref.size(); ++k) {
        if (!std::isfinite(out[k]) || !std::isfinite(ref[k]) ||
            !std::isfinite(scale[k]) || scale[k]<0)
            throw std::runtime_error("non-finite output/reference or invalid magnitude scale");
        const double diff = std::abs(out[k]-ref[k]);
        m.max_abs_err = std::max(m.max_abs_err, diff);
        m.max_pointwise_rel_err = std::max(m.max_pointwise_rel_err,
                                          diff/std::max(std::abs(ref[k]), denominator_floor));
        m.max_scaled_err = std::max(m.max_scaled_err, diff/std::max(scale[k], denominator_floor));
        squared_error += diff*diff;
        squared_reference += ref[k]*ref[k];
    }
    const double norm = std::sqrt(squared_reference);
    m.l2_rel_err = norm>0 ? std::sqrt(squared_error)/norm : 0;
    return m;
}

enum class WeakGate { none, underflow, flat };
inline WeakGate weakness(const std::vector<double>& ref, const std::vector<double>& scale) {
    if (ref.empty() || ref.size()!=scale.size()) throw std::runtime_error("invalid gate diagnostic arrays");
    const double peak = *std::max_element(scale.begin(), scale.end());
    if (peak < 1e-250) return WeakGate::underflow;
    const auto bounds = std::minmax_element(ref.begin(), ref.end());
    if ((*bounds.second-*bounds.first)/std::max(peak, denominator_floor)<1e-3)
        return WeakGate::flat;
    return WeakGate::none;
}
}

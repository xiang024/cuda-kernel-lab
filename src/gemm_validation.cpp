#include "gemm_validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>

namespace cuda_lab {

GemmReference make_device_fp64_reference(const std::vector<float>& a,
                                         const std::vector<float>& b, GemmShape shape);

namespace {

long double gamma(std::size_t k, int bits) {
    const long double q = 2.0L * static_cast<long double>(k) * std::ldexp(1.0L, -bits);
    if (q >= 1.0L) {
        throw std::invalid_argument("K is outside the forward-error model");
    }
    return q / (1.0L - q);
}

void validate_reference(const GemmReference& ref, GemmShape s) {
    s.validate();
    if (ref.shape.m != s.m || ref.shape.n != s.n || ref.shape.k != s.k ||
        ref.values.size() != s.c_elements() ||
        ref.absolute_product_sums.size() != s.c_elements()) {
        throw std::invalid_argument("Validation v2 requires a complete matching FP64 reference");
    }
    (void)gamma(s.k, 24);
}

struct Accumulator {
    ErrorReport result;
    double error2 = 0.0;
    double reference2 = 0.0;
    double bound2 = 0.0;

    void add(float actual, double expected, double bound, std::size_t index) {
        ++result.compared_elements;
        if (!std::isfinite(actual) || !std::isfinite(expected) || !std::isfinite(bound)) {
            ++result.nonfinite_elements;
            ++result.violating_elements;
            result.passed = false;
            result.max_absolute_error = std::numeric_limits<double>::infinity();
            error2 = std::numeric_limits<double>::infinity();
            if (result.first_bad_index == std::numeric_limits<std::size_t>::max()) {
                result.first_bad_index = index;
            }
            return;
        }
        const double error = std::abs(static_cast<double>(actual) - expected);
        result.max_absolute_error = std::max(result.max_absolute_error, error);
        result.absolute_tolerance = std::max(result.absolute_tolerance, bound);
        if (error > bound) {
            ++result.violating_elements;
            result.passed = false;
            if (result.first_bad_index == std::numeric_limits<std::size_t>::max()) {
                result.first_bad_index = index;
            }
        }
        error2 += error * error;
        reference2 += expected * expected;
        bound2 += bound * bound;
    }

    ErrorReport finish() {
        if (reference2 == 0.0) {
            result.relative_frobenius_error =
                (error2 == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
            result.relative_tolerance = 0.0;
        } else {
            result.relative_frobenius_error = std::sqrt(error2 / reference2);
            // Existing 100 ppm accuracy requirement is additional: it never
            // rescues an elementwise failure.
            result.relative_tolerance = std::min(1e-4, std::sqrt(bound2 / reference2));
        }
        result.passed =
            result.passed && result.relative_frobenius_error <= result.relative_tolerance;
        return result;
    }
};

}  // namespace

double fp32_entry_bound(double sum, std::size_t k) {
    if (!k || !std::isfinite(sum) || sum < 0.0) {
        throw std::invalid_argument("Invalid absolute product sum/K");
    }
    const long double g32 = gamma(k, 24);
    const long double g64 = gamma(k, 53);
    // Positive computed FP64 sum bounds the exact sum above by S_hat/(1-g64).
    // Include reference rounding and gradual-underflow error per operation.
    const long double upper = static_cast<long double>(sum) / (1.0L - g64);
    const long double underflow =
        2.0L * k * static_cast<long double>(std::numeric_limits<float>::denorm_min()) *
        (1.0L + g32);
    const long double bound = (g32 + g64) * upper + underflow;
    return std::nextafter(static_cast<double>(bound), std::numeric_limits<double>::infinity());
}

void fill_random(std::vector<float>& values, std::uint32_t seed) {
    std::mt19937 rng(seed);
    for (auto& v : values) {
        v = static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
    }
}

GemmReference make_reference(const std::vector<float>& a, const std::vector<float>& b,
                             GemmShape s, bool full_cpu) {
    s.validate();
    (void)gamma(s.k, 24);
    if (a.size() != s.a_elements() || b.size() != s.b_elements()) {
        throw std::invalid_argument("Reference input size mismatch");
    }
    if (s.c_elements() > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
        throw std::invalid_argument("FP64 byte count overflow");
    }
    for (const auto x : a) {
        if (!std::isfinite(x)) {
            throw std::invalid_argument("Non-finite input A");
        }
    }
    for (const auto x : b) {
        if (!std::isfinite(x)) {
            throw std::invalid_argument("Non-finite input B");
        }
    }
    if (!full_cpu) {
        return make_device_fp64_reference(a, b, s);
    }

    GemmReference ref;
    ref.shape = s;
    ref.scope = "full_cpu_fp64_v2";
    ref.cpu_checked_elements = s.c_elements();
    ref.values.assign(s.c_elements(), 0.0);
    ref.absolute_product_sums.assign(s.c_elements(), 0.0);

    // Independent FP64 i,p,j oracle; never rounds the reference to FP32.
    // A product of two finite FP32 numbers is exactly representable in FP64.
    for (std::size_t i = 0; i < s.m; ++i) {
        for (std::size_t p = 0; p < s.k; ++p) {
            const double av = a[i * s.k + p];
            for (std::size_t j = 0; j < s.n; ++j) {
                const double product = av * static_cast<double>(b[p * s.n + j]);
                ref.values[i * s.n + j] += product;
                ref.absolute_product_sums[i * s.n + j] += std::abs(product);
            }
        }
    }
    return ref;
}

ErrorReport compare_reference(const std::vector<float>& output, const GemmReference& ref,
                              GemmShape s) {
    validate_reference(ref, s);
    if (output.size() != s.c_elements()) {
        throw std::invalid_argument("Incorrect output length");
    }
    Accumulator accumulator;
    for (std::size_t i = 0; i < output.size(); ++i) {
        accumulator.add(output[i], ref.values[i],
                        fp32_entry_bound(ref.absolute_product_sums[i], s.k), i);
    }
    return accumulator.finish();
}

ErrorReport compare_gpu_outputs(const std::vector<float>& output,
                                const std::vector<float>& baseline, GemmShape s,
                                const GemmReference& ref) {
    const auto output_error = compare_reference(output, ref, s);
    const auto baseline_error = compare_reference(baseline, ref, s);
    Accumulator accumulator;
    accumulator.result.bitwise_comparison = true;
    for (std::size_t i = 0; i < output.size(); ++i) {
        accumulator.add(output[i], baseline[i],
                        2.0 * fp32_entry_bound(ref.absolute_product_sums[i], s.k), i);
        std::uint32_t a = 0;
        std::uint32_t b = 0;
        std::memcpy(&a, &output[i], sizeof(a));
        std::memcpy(&b, &baseline[i], sizeof(b));
        accumulator.result.bitwise_mismatches += (a != b);
    }
    auto result = accumulator.finish();
    result.passed = result.passed && output_error.passed && baseline_error.passed;
    return result;
}

std::string describe(const ErrorReport& r) {
    std::ostringstream text;
    text << std::scientific << std::setprecision(6) << "method=" << kValidationMethod
         << " max_abs=" << r.max_absolute_error
         << " relative_frobenius=" << r.relative_frobenius_error
         << " atol_max=" << r.absolute_tolerance << " rtol=" << r.relative_tolerance
         << " elements=" << r.compared_elements << " element_failures=" << r.violating_elements
         << " nonfinite=" << r.nonfinite_elements;
    if (r.bitwise_comparison) {
        text << " bitwise_mismatches=" << r.bitwise_mismatches;
    }
    text << ' ' << (r.passed ? "PASS" : "FAIL");
    return text.str();
}

}  // namespace cuda_lab

#include "gemm_validation.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace cuda_lab {
namespace {
double gamma(std::size_t k) {
    const double ku = static_cast<double>(k) * std::numeric_limits<float>::epsilon() / 2;
    if (ku >= 1) throw std::invalid_argument("K too large for the FP32 validation error bound");
    return ku / (1 - ku);
}

struct ErrorAccumulator {
    ErrorReport result;
    double error_squared = 0, reference_squared = 0, bound_squared = 0;
    void add(float actual, float expected, double bound) {
        if (!std::isfinite(actual) || !std::isfinite(expected) || !std::isfinite(bound)) {
            result.passed = false;
            result.max_absolute_error = std::numeric_limits<double>::infinity();
            error_squared = std::numeric_limits<double>::infinity();
            return;
        }
        const double error = std::abs(static_cast<double>(actual) - expected);
        result.max_absolute_error = std::max(result.max_absolute_error, error);
        result.absolute_tolerance = std::max(result.absolute_tolerance, bound);
        result.passed = result.passed && error <= bound;
        error_squared += error * error;
        reference_squared += static_cast<double>(expected) * expected;
        bound_squared += bound * bound;
    }
    ErrorReport finish() {
        if (reference_squared == 0) {
            result.relative_frobenius_error = error_squared == 0 ? 0 : std::numeric_limits<double>::infinity();
            result.relative_tolerance = 0;
        } else {
            result.relative_frobenius_error = std::sqrt(error_squared / reference_squared);
            // The forward bound can be very loose for large K. Independently
            // require <=100 ppm norm error for this project's bounded test data.
            result.relative_tolerance = std::min(1e-4, std::sqrt(bound_squared / reference_squared));
        }
        result.passed = result.passed && result.relative_frobenius_error <= result.relative_tolerance;
        return result;
    }
};
}  // namespace

void fill_random(std::vector<float>& values, std::uint32_t seed) {
    std::mt19937 generator(seed);
    // Exactly reproducible conversion from 24 random bits to [-1,1).
    for (auto& value : values)
        value = static_cast<float>(generator() >> 8) * 0x1p-23f - 1.0f;
}

GemmReference make_reference(const std::vector<float>& a, const std::vector<float>& b,
                             GemmShape shape, bool full) {
    shape.validate();
    if (a.size() != shape.a_elements() || b.size() != shape.b_elements())
        throw std::invalid_argument("Reference input sizes do not match GEMM shape");
    GemmReference ref;
    ref.scope = full ? "full_cpu_fp64" : "sampled_cpu_fp64";
    const auto count = shape.c_elements();
    if (full) {
        ref.indices.resize(count);
        for (std::size_t i = 0; i < count; ++i) ref.indices[i] = i;
        ref.values.resize(count);
        gemm_cpu(a.data(), b.data(), ref.values.data(), shape);
    } else {
        std::set<std::size_t> selected{0, shape.n - 1, (shape.m - 1) * shape.n, count - 1, count / 2};
        std::mt19937 generator(kGemmSeed + 2);
        while (selected.size() < std::min<std::size_t>(128, count)) {
            const std::uint64_t high = generator();
            const std::uint64_t bits = (high << 32) | generator();
            selected.insert(bits % count);
        }
        ref.indices.assign(selected.begin(), selected.end());
    }
    for (const auto index : ref.indices) {
        const auto row = index / shape.n, col = index % shape.n;
        double sum = 0, abs_sum = 0;
        for (std::size_t inner = 0; inner < shape.k; ++inner) {
            const double product = static_cast<double>(a[row * shape.k + inner]) *
                                   static_cast<double>(b[inner * shape.n + col]);
            sum += product;
            abs_sum += std::abs(product);
        }
        if (!full) ref.values.push_back(static_cast<float>(sum));
        ref.absolute_product_sums.push_back(abs_sum);
    }
    return ref;
}

ErrorReport compare_reference(const std::vector<float>& output,
                              const GemmReference& ref, GemmShape shape) {
    shape.validate();
    if (output.size() != shape.c_elements() || ref.indices.empty() ||
        ref.indices.size() != ref.values.size() || ref.indices.size() != ref.absolute_product_sums.size())
        throw std::invalid_argument("Invalid GEMM validation sizes");
    ErrorAccumulator accumulator;
    for (const auto value : output) {
        if (!std::isfinite(value)) {
            accumulator.add(value, 0, 0);
            return accumulator.finish();
        }
    }
    const double coefficient = 4 * gamma(shape.k);
    for (std::size_t i = 0; i < ref.indices.size(); ++i) {
        if (ref.indices[i] >= output.size()) throw std::invalid_argument("Invalid reference index");
        // Conservative FMA dot-product bound plus final FP32 reference rounding.
        const double bound = coefficient * ref.absolute_product_sums[i] +
                             std::numeric_limits<float>::epsilon() * std::abs(ref.values[i]) + 1e-7;
        accumulator.add(output[ref.indices[i]], ref.values[i], bound);
    }
    return accumulator.finish();
}

ErrorReport compare_gpu_outputs(const std::vector<float>& output,
                                const std::vector<float>& baseline, GemmShape shape) {
    shape.validate();
    if (output.size() != shape.c_elements() || baseline.size() != output.size())
        throw std::invalid_argument("Invalid GPU cross-check sizes");
    ErrorAccumulator accumulator;
    // |a|, |b| <= 1 implies sum |a*b| <= K. Allow error in both FP32 results.
    const double bound = 8 * gamma(shape.k) * static_cast<double>(shape.k) + 1e-7;
    for (std::size_t i = 0; i < output.size(); ++i) accumulator.add(output[i], baseline[i], bound);
    return accumulator.finish();
}

std::string describe(const ErrorReport& report) {
    std::ostringstream text;
    text << std::scientific << std::setprecision(6)
         << "max_abs=" << report.max_absolute_error
         << " relative_frobenius=" << report.relative_frobenius_error
         << " atol_max=" << report.absolute_tolerance
         << " rtol=" << report.relative_tolerance
         << ' ' << (report.passed ? "PASS" : "FAIL");
    return text.str();
}
}  // namespace cuda_lab

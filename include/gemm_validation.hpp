#pragma once

#include "gemm.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cuda_lab {

constexpr std::uint32_t kGemmSeed = 2026;
constexpr const char* kValidationMethod = "fp32_forward_v2_full";
void fill_random(std::vector<float>& values, std::uint32_t seed);

struct GemmReference {
    GemmShape shape{};
    std::vector<double> values;
    std::vector<double> absolute_product_sums;
    std::string scope;
    std::size_t cpu_checked_elements = 0;
};

// Both paths return ALL M*N FP64 values and absolute product sums. true uses
// the independent CPU oracle. false uses an untimed FP64 device oracle with
// independent CPU spot checks, avoiding cubic CPU work for large benchmarks.
GemmReference make_reference(const std::vector<float>& a, const std::vector<float>& b,
                             GemmShape shape, bool full_cpu = true);
// Forward error for 2*K FP32 rounding steps, FP64 reference error, underflow.
double fp32_entry_bound(double absolute_product_sum, std::size_t k);

struct ErrorReport {
    double max_absolute_error = 0;
    double relative_frobenius_error = 0;
    double absolute_tolerance = 0;
    double relative_tolerance = 0;
    std::size_t compared_elements = 0;
    std::size_t violating_elements = 0;
    std::size_t nonfinite_elements = 0;
    std::size_t first_bad_index = std::numeric_limits<std::size_t>::max();
    bool bitwise_comparison = false;
    std::size_t bitwise_mismatches = 0;
    bool passed = true;
};

ErrorReport compare_reference(const std::vector<float>& output,
                              const GemmReference& reference, GemmShape shape);
// Both arrays must also pass a COMPLETE FP64 reference. Numeric equality and
// bytewise equality (including the sign of zero) are reported separately.
ErrorReport compare_gpu_outputs(const std::vector<float>& output,
                                const std::vector<float>& baseline, GemmShape shape,
                                const GemmReference& reference);
std::string describe(const ErrorReport& report);

}  // namespace cuda_lab

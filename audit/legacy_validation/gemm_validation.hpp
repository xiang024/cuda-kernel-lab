#pragma once

#include "gemm.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace cuda_lab {

constexpr std::uint32_t kGemmSeed = 2026;
void fill_random(std::vector<float>& values, std::uint32_t seed);

struct GemmReference {
    std::vector<std::size_t> indices;
    std::vector<float> values;
    std::vector<double> absolute_product_sums;
    std::string scope;
};

// Full CPU reference for tests/small benchmarks; 128 deterministic CPU output
// samples for larger benchmarks, including corners. No GPU results are inputs.
GemmReference make_reference(const std::vector<float>& a, const std::vector<float>& b,
                             GemmShape shape, bool full);

struct ErrorReport {
    double max_absolute_error = 0;
    double relative_frobenius_error = 0;
    double absolute_tolerance = 0;
    double relative_tolerance = 0;
    bool passed = true;
};

ErrorReport compare_reference(const std::vector<float>& output,
                              const GemmReference& reference, GemmShape shape);
// Full-array cross-check for the generated [-1,1] benchmark input domain.
ErrorReport compare_gpu_outputs(const std::vector<float>& output,
                                const std::vector<float>& baseline, GemmShape shape);
std::string describe(const ErrorReport& report);

}  // namespace cuda_lab

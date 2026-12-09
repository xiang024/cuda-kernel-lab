#include "gemm_test_utils.cuh"
#include "gemm_validation.hpp"
#include "gpu_resources.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cuda_lab;

namespace {

std::size_t checks = 0;

void require(bool condition, const char* name) {
    if (!condition) {
        throw std::runtime_error(name);
    }
    ++checks;
    std::cout << "PASS regression: " << name << '\n';
}

template <class F>
void invalid(F operation, const char* name) {
    bool rejected = false;
    try {
        operation();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, name);
}

void host_tests() {
    // Analytic exact CPU truth: A=B=1/64, K=4096 => C=1 and sum|a*b|=1.
    // 1024^2 outputs dilute a single 0.1 error below the 1e-4 norm threshold.
    // Entry 1 was outside the old sampled acceptance set for this shape.
    const GemmShape s{1024, 1024, 4096};
    GemmReference ref;
    ref.shape = s;
    ref.scope = "analytic_exact_regression";
    ref.values.assign(s.c_elements(), 1.0);
    ref.absolute_product_sums.assign(s.c_elements(), 1.0);

    std::vector<float> correct(s.c_elements(), 1.0f);
    std::vector<float> bad = correct;
    require(compare_reference(correct, ref, s).passed, "analytic complete reference accepted");

    bad[1] = 1.1f;
    const auto local = compare_reference(bad, ref, s);
    require(!local.passed && local.violating_elements == 1 &&
                local.compared_elements == s.c_elements(),
            "formerly unsampled local 0.1 error rejected elementwise");
    require(local.relative_frobenius_error <= local.relative_tolerance,
            "local-error regression would pass Frobenius alone");
    require(!compare_gpu_outputs(bad, correct, s, ref).passed,
            "complete GPU cross-check rejects local corruption");
    require(!compare_gpu_outputs(bad, bad, s, ref).passed,
            "matching wrong outputs cannot validate one another");

    bad = correct;
    bad[1] += 0.01f;
    bad[1009] -= 0.01f;
    bad.back() += 0.02f;
    require(compare_reference(bad, ref, s).violating_elements == 3,
            "multiple localized errors rejected");

    for (const float value :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity()}) {
        bad = correct;
        bad.back() = value;
        const auto r = compare_reference(bad, ref, s);
        require(!r.passed && r.nonfinite_elements == 1 && r.compared_elements == bad.size(),
                "NaN/Inf rejected over full output");
    }

    bad = correct;
    bad[1] = std::nextafter(1.0f, 2.0f);
    require(compare_reference(bad, ref, s).passed,
            "one-ULP rounding within the theoretical bound accepted");

    auto changed = ref;
    std::fill(changed.values.begin(), changed.values.end(), 2.0);
    std::fill(changed.absolute_product_sums.begin(), changed.absolute_product_sums.end(), 2.0);
    require(!compare_reference(correct, changed, s).passed,
            "finite output from prior inputs rejected");

    auto partial = ref;
    partial.values.pop_back();
    invalid([&] { compare_reference(correct, partial, s); },
            "partial reference cannot produce PASS");
    invalid([&] { compare_reference(std::vector<float>{1.0f}, ref, s); },
            "partial output cannot produce PASS");
    invalid([] { fp32_entry_bound(-1.0, 4); }, "invalid magnitude sum rejected");
    invalid([] { fp32_entry_bound(1.0, 8388608); }, "unusable gamma bound rejected");

    const GemmShape z{1, 1, 1};
    const auto zeros = make_reference({0.0f}, {1.0f}, z, true);
    const auto signed_zero = compare_gpu_outputs({0.0f}, {-0.0f}, z, zeros);
    require(signed_zero.passed && signed_zero.max_absolute_error == 0.0 &&
                signed_zero.bitwise_mismatches == 1,
            "numeric equality is distinct from bitwise equality");
    require(compare_gpu_outputs({0.0f}, {0.0f}, z, zeros).bitwise_mismatches == 0,
            "bitwise identity explicitly counted");
    require(make_reference({4097.0f, -16785408.0f}, {4097.0f, 1.0f}, {1, 1, 2}, true).values[0] ==
                1.0,
            "reference multiplication is independently FP64");
    require(make_reference({16777216.0f, 1.0f, -16777216.0f}, {1.0f, 1.0f, 1.0f}, {1, 1, 3}, true)
                    .values[0] == 1.0,
            "reference accumulation is independently FP64");
}

__global__ void fixture_copy(const float* source, float* output, std::size_t count,
                             std::size_t skip) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count && i != skip) {
        output[i] = source[i];
    }
}

void device_tests() {
    CudaStream stream;
    const GemmShape s{17, 19, 23};
    std::vector<float> a(s.a_elements());
    std::vector<float> b(s.b_elements());
    fill_random(a, 2026);
    fill_random(b, 2027);
    const auto ref = make_reference(a, b, s, true);

    std::vector<float> expected(s.c_elements());
    std::vector<float> output(s.c_elements());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<float>(ref.values[i]);
    }

    GuardedDeviceBuffer source(expected.size());
    GuardedDeviceBuffer dc(output.size());
    source.reset(stream.get());
    dc.reset(stream.get());
    require(reinterpret_cast<std::uintptr_t>(dc.data()) % 256 == 0,
            "guard regions retain original 256-byte alignment");
    CUDA_CHECK(cudaMemcpyAsync(source.data(), expected.data(), expected.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream.get()));

    auto download = [&] {
        CUDA_CHECK(cudaMemcpyAsync(output.data(), dc.data(), output.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream.get()));
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        dc.check_guards(stream.get());
    };

    fixture_copy<<<2, 256, 0, stream.get()>>>(source.data(), dc.data(), output.size(),
                                              std::numeric_limits<std::size_t>::max());
    CUDA_CHECK(cudaGetLastError());
    download();
    require(compare_reference(output, ref, s).passed, "fresh fixture output passes");

    dc.poison(stream.get());
    // Deliberate no-op after a previous good output: poison prevents stale PASS.
    download();
    require(!compare_reference(output, ref, s).passed,
            "no-op computation cannot retain previous PASS");

    dc.poison(stream.get());
    fixture_copy<<<2, 256, 0, stream.get()>>>(source.data(), dc.data(), output.size(), 1);
    CUDA_CHECK(cudaGetLastError());
    download();
    require(compare_reference(output, ref, s).nonfinite_elements == 1,
            "single missing GPU store rejected");

    const std::uint32_t changed_nan_guard = 0x7fc12345u;
    for (const bool prefix : {true, false}) {
        dc.reset(stream.get());
        CUDA_CHECK(cudaMemcpyAsync(prefix ? dc.data() - 1 : dc.data() + output.size(),
                                   &changed_nan_guard, sizeof(changed_nan_guard),
                                   cudaMemcpyHostToDevice, stream.get()));
        bool rejected = false;
        try {
            dc.check_guards(stream.get());
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "exact guard bits detect even a NaN canary overwrite");
    }

    source.check_guards(stream.get());
    dc.reset(stream.get());
    dc.check_guards(stream.get());
    source.release();
    dc.release();
    stream.close();

    for (const auto shape : {GemmShape{32, 36, 20}, GemmShape{17, 19, 23}}) {
        std::vector<float> x(shape.a_elements());
        std::vector<float> y(shape.b_elements());
        fill_random(x, 3001);
        fill_random(y, 3002);
        const auto cpu = make_reference(x, y, shape, true);
        const auto gpu = make_reference(x, y, shape, false);
        bool match = true;
        for (std::size_t i = 0; i < cpu.values.size(); ++i) {
            const double q = 2.0 * shape.k * std::ldexp(1.0, -53);
            const double g = q / (1.0 - q);
            const double bound = std::nextafter(2.0 * g * cpu.absolute_product_sums[i] / (1.0 - g),
                                                INFINITY);
            match = match && std::abs(cpu.values[i] - gpu.values[i]) <= bound &&
                    std::abs(cpu.absolute_product_sums[i] - gpu.absolute_product_sums[i]) <= bound;
        }
        require(match, "complete FP64 device oracle agrees with independent full CPU oracle");
        require(gpu.values.size() == shape.c_elements(), "device reference covers every output");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool cpu_only = argc == 2 && std::string(argv[1]) == "--cpu-only";
        if (argc > 1 && !cpu_only) {
            throw std::invalid_argument("Usage: gemm_validation_regression [--cpu-only]");
        }
        host_tests();
        if (!cpu_only) {
            device_tests();
        }
        std::cout << "PASS " << checks << " validation regressions; " << kValidationMethod << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}

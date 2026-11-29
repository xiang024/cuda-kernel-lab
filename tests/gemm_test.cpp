#include "gemm.hpp"
#include "gemm_validation.hpp"
#include "gpu_resources.cuh"
#include "gemm_test_utils.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cuda_lab;

namespace {
template <typename Operation>
void expect_invalid(Operation operation) {
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument was not thrown");
}

void test_contracts() {
    expect_invalid([] { GemmShape{0, 1, 1}.validate(); });
    expect_invalid([] { GemmShape{1, 0, 1}.validate(); });
    expect_invalid([] { GemmShape{1, 1, 0}.validate(); });
    const auto max = std::numeric_limits<std::size_t>::max();
    expect_invalid([=] { GemmShape{max, 2, 2}.validate(); });
    expect_invalid([=] { GemmShape{max / sizeof(float) + 1, 1, 1}.validate(); });
    expect_invalid([=] { DeviceBuffer<float> too_large(max); });
    expect_invalid([] { DeviceBuffer<float> empty(0); });
    expect_invalid([] { gemm_cpu(nullptr, nullptr, nullptr, {1, 1, 1}); });
    expect_invalid([] { gemm_naive(nullptr, nullptr, nullptr, {1, 1, 1}); });
    const GemmShape shape{1, 1, 1};
    const auto reference = make_reference({1}, {1}, shape, true);
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(), 2.0f}) {
        if (compare_reference({bad}, reference, shape).passed)
            throw std::runtime_error("Validator accepted invalid output");
    }
    // An independent hand-computed oracle also validates the CPU implementation.
    const std::vector<float> a{1, -2, 3, 4, 5, -6}, b{7, 8, 9, 10, -11, 12};
    std::vector<float> c(4);
    gemm_cpu(a.data(), b.data(), c.data(), {2, 2, 3});
    if (c != std::vector<float>{-44, 24, 139, 10})
        throw std::runtime_error("Hand-computed CPU reference test failed");
    std::vector<float> cancellation(1);
    const std::vector<float> a_cancel{16777216, 1, -16777216}, b_cancel{1, 1, 1};
    gemm_cpu(a_cancel.data(), b_cancel.data(), cancellation.data(), {1, 1, 3});
    if (cancellation[0] != 1) throw std::runtime_error("CPU accumulation is not double precision");
    const std::vector<float> a_product{4097, -16785408}, b_product{4097, 1};
    gemm_cpu(a_product.data(), b_product.data(), cancellation.data(), {1, 1, 2});
    if (cancellation[0] != 1) throw std::runtime_error("CPU multiplication is not double precision");
    std::cout << "PASS host contracts, overflow checks, non-finite detection, CPU oracle\n";
}

void run_case(GemmShape shape, const std::string& pattern, CublasGemm& cublas,
              cudaStream_t stream) {
    std::vector<float> a(shape.a_elements()), b(shape.b_elements()), output(shape.c_elements());
    fill_random(a, kGemmSeed);
    fill_random(b, kGemmSeed + 1);
    if (pattern == "zero_a") std::fill(a.begin(), a.end(), 0);
    if (pattern == "zero_b") std::fill(b.begin(), b.end(), 0);
    if (pattern == "negative") {
        for (auto& value : a) value = -std::abs(value);
        for (auto& value : b) value = -std::abs(value);
    }
    if (pattern == "identity_left") {
        std::fill(a.begin(), a.end(), 0);
        for (std::size_t i = 0; i < shape.m; ++i) a[i * shape.k + i] = 1;
    }
    if (pattern == "identity_right") {
        std::fill(b.begin(), b.end(), 0);
        for (std::size_t i = 0; i < shape.k; ++i) b[i * shape.n + i] = 1;
    }
    const auto ref = make_reference(a, b, shape, true);
    GuardedDeviceBuffer da(a.size()), db(b.size()), dc(output.size());
    da.reset(stream); db.reset(stream); dc.reset(stream);
    CUDA_CHECK(cudaMemcpyAsync(da.data(), a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(db.data(), b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    for (const bool use_cublas : {false, true}) {
        // Poison output to detect incomplete writes; beta=0 must ignore old C.
        dc.poison(stream);
        if (use_cublas) cublas(da.data(), db.data(), dc.data(), shape);
        else gemm_naive(da.data(), db.data(), dc.data(), shape, stream);
        CUDA_CHECK(cudaMemcpyAsync(output.data(), dc.data(), output.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        da.check_guards(stream); db.check_guards(stream); dc.check_guards(stream);
        const auto report = compare_reference(output, ref, shape);
        std::cout << (use_cublas ? "cublas" : "naive") << " M=" << shape.m << " N=" << shape.n
                  << " K=" << shape.k << ' ' << pattern << ' ' << describe(report) << '\n';
        if (!report.passed) throw std::runtime_error("GEMM correctness failure");
    }
    dc.release(); db.release(); da.release();
}
}  // namespace

int main() {
    try {
        test_contracts();
        CudaStream stream;
        CublasGemm cublas(stream.get());
        std::cout << "Seed=" << kGemmSeed << " cuBLAS=" << cublas.version()
                  << " FP32_PEDANTIC (TF32 disabled), non-default stream\n";
        for (const auto shape : {GemmShape{1, 1, 1}, {2, 3, 4}, {15, 17, 19},
                                 {127, 129, 131}, {256, 256, 256}, {1, 17, 3}, {3, 1, 5}, {3, 5, 1}})
            run_case(shape, "random", cublas, stream.get());
        run_case({15, 17, 19}, "zero_a", cublas, stream.get());
        run_case({15, 17, 19}, "zero_b", cublas, stream.get());
        run_case({15, 17, 19}, "negative", cublas, stream.get());
        run_case({17, 19, 17}, "identity_left", cublas, stream.get());
        run_case({15, 19, 19}, "identity_right", cublas, stream.get());
        cublas.close();
        stream.close();
        std::cout << "All 13 cases / 26 GPU comparisons passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

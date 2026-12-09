#include "gemm_validation.hpp"
#include "gpu_resources.cuh"

#include <algorithm>
#include <cmath>
#include <random>
#include <set>
#include <stdexcept>

namespace cuda_lab {
namespace {

// Untimed validation oracle only. No tiling, performance selection, or FP32
// kernel implementation is reused. Products and both sums are FP64.
__global__ void fp64_reference_kernel(const float* a, const float* b, double* values, double* sums,
                                      std::size_t m, std::size_t n, std::size_t k) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= m * n) {
        return;
    }
    const auto row = index / n;
    const auto col = index % n;
    double sum = 0.0;
    double magnitude = 0.0;
    for (std::size_t p = 0; p < k; ++p) {
        const double product = static_cast<double>(a[row * k + p]) * static_cast<double>(b[p * n + col]);
        sum += product;
        magnitude += fabs(product);
    }
    values[index] = sum;
    sums[index] = magnitude;
}

}  // namespace

GemmReference make_device_fp64_reference(const std::vector<float>& a, const std::vector<float>& b,
                                         GemmShape s) {
    GemmReference ref;
    ref.shape = s;
    ref.scope = "full_gpu_fp64_cpu_spotchecked_v2";
    ref.values.resize(s.c_elements());
    ref.absolute_product_sums.resize(s.c_elements());

    const auto blocks = (s.c_elements() - 1) / 256 + 1;
    if (blocks > 2147483647u) {
        throw std::invalid_argument("FP64 oracle grid limit exceeded");
    }

    CudaStream stream;
    DeviceBuffer<float> da(a.size());
    DeviceBuffer<float> db(b.size());
    DeviceBuffer<double> values(ref.values.size());
    DeviceBuffer<double> sums(ref.values.size());

    CUDA_CHECK(cudaMemcpyAsync(da.data(), a.data(), a.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(db.data(), b.data(), b.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream.get()));
    CUDA_CHECK(cudaMemsetAsync(values.data(), 0xff, ref.values.size() * sizeof(double), stream.get()));
    CUDA_CHECK(cudaMemsetAsync(sums.data(), 0xff, ref.values.size() * sizeof(double), stream.get()));

    fp64_reference_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream.get()>>>(
        da.data(), db.data(), values.data(), sums.data(), s.m, s.n, s.k);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(ref.values.data(), values.data(),
                               ref.values.size() * sizeof(double), cudaMemcpyDeviceToHost,
                               stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(ref.absolute_product_sums.data(), sums.data(),
                               ref.values.size() * sizeof(double), cudaMemcpyDeviceToHost,
                               stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    for (std::size_t i = 0; i < ref.values.size(); ++i) {
        if (!std::isfinite(ref.values[i]) || !std::isfinite(ref.absolute_product_sums[i])) {
            throw std::runtime_error("Incomplete/non-finite FP64 oracle output");
        }
    }

    // CPU samples validate the oracle, not an acceptance mask for GPU outputs.
    std::set<std::size_t> indices{0, s.n - 1, (s.m - 1) * s.n, s.c_elements() - 1,
                                  s.c_elements() / 2};
    std::mt19937 rng(kGemmSeed + 17);
    while (indices.size() < std::min<std::size_t>(128, s.c_elements())) {
        indices.insert(static_cast<std::size_t>(rng()) % s.c_elements());
    }

    const double q = 2.0 * static_cast<double>(s.k) * std::ldexp(1.0, -53);
    const double g = q / (1.0 - q);
    for (const auto index : indices) {
        const auto row = index / s.n;
        const auto col = index % s.n;
        double sum = 0.0;
        double magnitude = 0.0;
        for (std::size_t p = 0; p < s.k; ++p) {
            const double product =
                static_cast<double>(a[row * s.k + p]) * static_cast<double>(b[p * s.n + col]);
            sum += product;
            magnitude += std::abs(product);
        }
        const double bound = std::nextafter(2.0 * g * magnitude / (1.0 - g), INFINITY);
        if (std::abs(ref.values[index] - sum) > bound ||
            std::abs(ref.absolute_product_sums[index] - magnitude) > bound) {
            throw std::runtime_error("FP64 device oracle disagrees with independent CPU check");
        }
    }

    ref.cpu_checked_elements = indices.size();
    sums.release();
    values.release();
    db.release();
    da.release();
    stream.close();
    return ref;
}

}  // namespace cuda_lab

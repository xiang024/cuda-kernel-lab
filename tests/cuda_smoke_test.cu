#include "cuda_utils.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr unsigned int kThreadsPerBlock = 256;
constexpr unsigned int kSeed = 2026;

__global__ void vector_add(const float* a, const float* b, float* c,
                           std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                              threadIdx.x;
    if (index < count) {
        c[index] = a[index] + b[index];
    }
}

void verify_vector_add(std::size_t count) {
    std::vector<float> a(count), b(count), reference(count), result(count);
    std::mt19937 generator(kSeed);
    // Binary fractions are exactly representable; input generation is repeatable.
    for (std::size_t i = 0; i < count; ++i) {
        a[i] = (static_cast<int>(generator() % 2049u) - 1024) / 8.0f;
        b[i] = (static_cast<int>(generator() % 2049u) - 1024) / 8.0f;
        reference[i] = a[i] + b[i];
    }

    cuda_lab::DeviceBuffer<float> device_a(count), device_b(count), device_c(count);
    const std::size_t bytes = count * sizeof(float);
    CUDA_CHECK(cudaMemcpy(device_a.data(), a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b.data(), b.data(), bytes, cudaMemcpyHostToDevice));

    // Ceiling division covers the last partial block; the kernel guards its tail.
    const unsigned int blocks = static_cast<unsigned int>(
        (count + kThreadsPerBlock - 1) / kThreadsPerBlock);
    vector_add<<<blocks, kThreadsPerBlock>>>(device_a.data(), device_b.data(),
                                           device_c.data(), count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result.data(), device_c.data(), bytes, cudaMemcpyDeviceToHost));

    float max_absolute_error = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        const float error = std::fabs(result[i] - reference[i]);
        if (!std::isfinite(result[i]) || error != 0.0f) {
            throw std::runtime_error("CPU/GPU mismatch at index " + std::to_string(i) +
                                     " for N=" + std::to_string(count));
        }
        max_absolute_error = std::max(max_absolute_error, error);
    }

    device_c.release();
    device_b.release();
    device_a.release();
    std::cout << "PASS N=" << count << " blocks=" << blocks
              << " threads=" << kThreadsPerBlock
              << " max_absolute_error=" << max_absolute_error << '\n';
}

}  // namespace

int main() {
    try {
        int device_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&device_count));
        if (device_count == 0) {
            throw std::runtime_error("No CUDA device available");
        }
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
        int driver_version = 0;
        int runtime_version = 0;
        CUDA_CHECK(cudaDriverGetVersion(&driver_version));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
        std::cout << "GPU: " << properties.name << "\nCompute capability: "
                  << properties.major << '.' << properties.minor
                  << "\nGlobal memory (bytes): " << properties.totalGlobalMem
                  << "\nCUDA driver API version: " << driver_version
                  << "\nCUDA runtime version: " << runtime_version
                  << "\nSeed: " << kSeed << '\n';

        for (const std::size_t count : {1u, 255u, 256u, 257u, 1000003u}) {
            verify_vector_add(count);
        }
        std::cout << "All vector addition smoke tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

#include "reduction.hpp"
#include "cuda_utils.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cuda_lab::reduction {
namespace {

__global__ void sum_atomic_block(const float* input, float* output,
                                 std::size_t count) {
    float partial = 0.0f;
    // Adjacent lanes read adjacent elements; the loop also covers irregular tails.
    for (std::size_t i = threadIdx.x; i < count; i += blockDim.x)
        partial += input[i];
    if (threadIdx.x < count)
        atomicAdd(output, partial);
}

}  // namespace

void sum_baseline(const float* input, float* output, std::size_t count,
                  unsigned threads_per_block, cudaStream_t stream) {
    if (!output || (count != 0 && !input) || threads_per_block == 0 ||
        threads_per_block > 1024 ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("Invalid reduction pointer, count or block size");
    const auto in = reinterpret_cast<std::uintptr_t>(input);
    const auto out = reinterpret_cast<std::uintptr_t>(output);
    if (out % alignof(float) || (count && in % alignof(float)) ||
        (count && out >= in && out - in < count * sizeof(float)))
        throw std::invalid_argument("Reduction requires aligned, non-overlapping storage");
    int device = 0, max_threads = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerBlock, device));
    if (threads_per_block > static_cast<unsigned>(max_threads))
        throw std::invalid_argument("Reduction block size exceeds device limit");

    // Reset on the same stream: repeated calls overwrite rather than accumulate.
    CUDA_CHECK(cudaMemsetAsync(output, 0, sizeof(float), stream));
    if (count != 0) {
        sum_atomic_block<<<1, threads_per_block, 0, stream>>>(input, output, count);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace cuda_lab::reduction

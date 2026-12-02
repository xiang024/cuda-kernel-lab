#include "reduction.hpp"
#include "cuda_utils.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cuda_lab::reduction {
namespace {

__global__ void sum_shared_block(const float* input, float* output,
                                 std::size_t count) {
    extern __shared__ float partials[];
    const unsigned tid = threadIdx.x;
    float partial = 0.0f;
    for (std::size_t i = tid; i < count; i += blockDim.x)
        partial += input[i];
    // Every thread initializes its slot, even if it has no input elements.
    partials[tid] = partial;
    __syncthreads();

    for (unsigned active = blockDim.x; active > 1;) {
        const unsigned next = (active + 1) / 2;
        // Destinations [0,active-next) and sources [next,active) are disjoint.
        // An odd middle element remains in the lower active prefix unchanged.
        if (tid < active - next)
            partials[tid] += partials[tid + next];
        __syncthreads();  // All threads participate, including inactive lanes.
        active = next;
    }
    if (tid == 0) output[0] = partials[0];
}

}  // namespace

void sum_shared_tree(const float* input, float* output, std::size_t count,
                     unsigned threads_per_block, cudaStream_t stream) {
    if (!output || (count != 0 && !input) || !threads_per_block ||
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
    if (!count) {
        CUDA_CHECK(cudaMemsetAsync(output, 0, sizeof(float), stream));
        return;
    }
    sum_shared_block<<<1, threads_per_block, threads_per_block * sizeof(float), stream>>>(
        input, output, count);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_lab::reduction

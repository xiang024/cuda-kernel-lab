#include "reduction.hpp"
#include "cuda_utils.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cuda_lab::reduction {
namespace {

constexpr unsigned kWarpSize = 32;

__device__ __forceinline__ unsigned prefix_mask(unsigned lanes) {
    // Branch before shifting: a 32-bit shift by 32 would be undefined.
    return lanes == kWarpSize ? 0xffffffffu : (1u << lanes) - 1u;
}

// Every physical lane named in mask calls every shuffle. Values occupy a
// contiguous prefix; invalid partners read self and never enter the addition.
__device__ __forceinline__ float shuffle_sum(float value, unsigned mask,
                                            unsigned values) {
    const unsigned lane = threadIdx.x % kWarpSize;
    for (unsigned offset = kWarpSize / 2; offset > 0; offset /= 2) {
        const unsigned partner = lane + offset;
        const unsigned source = partner < values ? partner : lane;
        const float other = __shfl_sync(mask, value, source, kWarpSize);
        if (partner < values) value += other;
    }
    return value;  // Only lane zero's complete sum is consumed.
}

__global__ void sum_warp_block(const float* input, float* output, std::size_t count) {
    __shared__ float warp_sums[kWarpSize];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % kWarpSize;
    const unsigned warp = tid / kWarpSize;
    const unsigned remaining = blockDim.x - warp * kWarpSize;
    const unsigned lanes = remaining < kWarpSize ? remaining : kWarpSize;
    const unsigned warps = (blockDim.x + kWarpSize - 1) / kWarpSize;

    float partial = 0.0f;
    for (std::size_t i = tid; i < count; i += blockDim.x)
        partial += input[i];
    partial = shuffle_sum(partial, prefix_mask(lanes), lanes);
    if (lane == 0) warp_sums[warp] = partial;
    __syncthreads();  // Publish all warp leaders' shared stores before warp zero reads.

    if (warp == 0) {
        float block_sum = lane < warps ? warp_sums[lane] : 0.0f;
        block_sum = shuffle_sum(block_sum, prefix_mask(lanes), warps);
        if (lane == 0) output[0] = block_sum;
    }
}

}  // namespace

void sum_warp_shuffle(const float* input, float* output, std::size_t count,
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
    sum_warp_block<<<1, threads_per_block, 0, stream>>>(input, output, count);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_lab::reduction

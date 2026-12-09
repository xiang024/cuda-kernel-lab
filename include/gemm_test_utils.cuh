#pragma once

#include "cuda_utils.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cuda_lab {

// Float buffers for validation with exact canaries and a 256-byte prefix.
// Optional +1 float displacement is exclusively a deliberate fallback test.
class GuardedDeviceBuffer {
    static constexpr std::size_t Guard = 64;
    static constexpr std::uint32_t Canary = 0xa5a5a5a5u;

    static std::size_t capacity(std::size_t n, std::size_t offset) {
        const auto limit = std::numeric_limits<std::size_t>::max() / sizeof(float);
        if (!n || offset > 1 || n > limit - 2 * Guard - offset) {
            throw std::invalid_argument("Guarded buffer size/offset invalid");
        }
        return n + 2 * Guard + offset;
    }

    DeviceBuffer<float> storage_;
    std::size_t count_;
    std::size_t prefix_;

public:
    explicit GuardedDeviceBuffer(std::size_t n, std::size_t offset = 0)
        : storage_(capacity(n, offset)), count_(n), prefix_(Guard + offset) {
        if (reinterpret_cast<std::uintptr_t>(storage_.data() + Guard) % 256) {
            throw std::runtime_error("Expected 256-byte cudaMalloc alignment");
        }
    }

    float* data() const { return storage_.data() + prefix_; }

    void reset(cudaStream_t stream) {
        CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0xa5, prefix_ * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(data() + count_, 0xa5, Guard * sizeof(float), stream));
        poison(stream);
    }

    void poison(cudaStream_t stream) {
        // Do not reset guards here: an earlier out-of-bounds write must persist.
        CUDA_CHECK(cudaMemsetAsync(data(), 0xff, count_ * sizeof(float), stream));
    }

    void check_guards(cudaStream_t stream) const {
        std::vector<std::uint32_t> guards(prefix_ + Guard);
        CUDA_CHECK(cudaMemcpyAsync(guards.data(), storage_.data(), prefix_ * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(guards.data() + prefix_, data() + count_, Guard * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (const auto x : guards) {
            if (x != Canary) {
                throw std::runtime_error("GEMM guard region changed");
            }
        }
    }

    void release() { storage_.release(); }
};

}  // namespace cuda_lab

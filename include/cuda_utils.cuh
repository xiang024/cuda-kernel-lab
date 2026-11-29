#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace cuda_lab {

inline void check_cuda(cudaError_t status, const char* expression,
                       const char* file, int line) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 ": " + expression + ": " + cudaGetErrorString(status));
    }
}

}  // namespace cuda_lab

#define CUDA_CHECK(expression) \
    ::cuda_lab::check_cuda((expression), #expression, __FILE__, __LINE__)

namespace cuda_lab {

// Own a device allocation so exceptions also release GPU memory.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::invalid_argument("DeviceBuffer requires a positive, representable byte count");
        }
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)));
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() noexcept {
        if (data_ != nullptr) {
            const cudaError_t status = cudaFree(data_);
            if (status != cudaSuccess) {
                std::fprintf(stderr, "cudaFree during cleanup: %s\n",
                             cudaGetErrorString(status));
            }
        }
    }

    T* data() const noexcept { return data_; }

    // Explicit release makes cleanup errors fail the normal test path.
    void release() {
        if (data_ != nullptr) {
            CUDA_CHECK(cudaFree(data_));
            data_ = nullptr;
        }
    }

private:
    T* data_ = nullptr;
};

}  // namespace cuda_lab

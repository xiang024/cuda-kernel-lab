#pragma once

#include "cuda_utils.cuh"

namespace cuda_lab {

class CudaStream {
public:
    CudaStream() { CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    ~CudaStream() noexcept {
        if (stream_) {
            const auto status = cudaStreamDestroy(stream_);
            if (status != cudaSuccess)
                std::fprintf(stderr, "cudaStreamDestroy: %s\n", cudaGetErrorString(status));
        }
    }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t get() const noexcept { return stream_; }
    void close() {
        if (stream_) {
            CUDA_CHECK(cudaStreamDestroy(stream_));
            stream_ = nullptr;
        }
    }
private:
    cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~CudaEvent() noexcept {
        if (event_) {
            const auto status = cudaEventDestroy(event_);
            if (status != cudaSuccess)
                std::fprintf(stderr, "cudaEventDestroy: %s\n", cudaGetErrorString(status));
        }
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t get() const noexcept { return event_; }
    void close() {
        if (event_) {
            CUDA_CHECK(cudaEventDestroy(event_));
            event_ = nullptr;
        }
    }
private:
    cudaEvent_t event_ = nullptr;
};

}  // namespace cuda_lab

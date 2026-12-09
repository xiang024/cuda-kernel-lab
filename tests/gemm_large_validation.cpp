#include "gemm_kernels.hpp"
#include "gemm_test_utils.cuh"
#include "gemm_validation.hpp"
#include "gpu_resources.cuh"

#include <iostream>
#include <stdexcept>
#include <vector>

// Correctness only: no timer, repetitions, GFLOPS, or performance selection.
int main() {
    using namespace cuda_lab;
    try {
        const GemmShape s{4096, 4096, 4096};
        std::vector<float> a(s.a_elements());
        std::vector<float> b(s.b_elements());
        std::vector<float> output(s.c_elements());
        std::vector<float> baseline(s.c_elements());
        fill_random(a, kGemmSeed);
        fill_random(b, kGemmSeed + 1);

        std::cout << "Building complete FP64 reference, outside all performance timing." << std::endl;
        const auto reference = make_reference(a, b, s, false);

        CudaStream stream;
        CublasGemm cublas(stream.get());
        GuardedDeviceBuffer da(a.size());
        GuardedDeviceBuffer db(b.size());
        GuardedDeviceBuffer dc(output.size());
        da.reset(stream.get());
        db.reset(stream.get());
        dc.reset(stream.get());

        CUDA_CHECK(cudaMemcpyAsync(da.data(), a.data(), a.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream.get()));
        CUDA_CHECK(cudaMemcpyAsync(db.data(), b.data(), b.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream.get()));

        auto download = [&](std::vector<float>& values) {
            CUDA_CHECK(cudaMemcpyAsync(values.data(), dc.data(), values.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream.get()));
            CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            da.check_guards(stream.get());
            db.check_guards(stream.get());
            dc.check_guards(stream.get());
        };

        dc.poison(stream.get());
        cublas(da.data(), db.data(), dc.data(), s);
        download(baseline);
        const auto library = compare_reference(baseline, reference, s);
        std::cout << "cublas " << describe(library) << std::endl;
        if (!library.passed) {
            throw std::runtime_error("Full FP64 reference rejected cuBLAS");
        }

        for (const auto& kernel : gemm_kernels()) {
            dc.poison(stream.get());
            kernel.launch(da.data(), db.data(), dc.data(), s, stream.get());
            download(output);
            const auto error = compare_reference(output, reference, s);
            const auto cross = compare_gpu_outputs(output, baseline, s, reference);
            std::cout << kernel.name << ' ' << describe(error) << " cross=" << describe(cross)
                      << std::endl;
            if (!error.passed || !cross.passed) {
                throw std::runtime_error("Full-output correctness failure");
            }
        }

        dc.release();
        db.release();
        da.release();
        cublas.close();
        stream.close();
        std::cout << "PASS 20 untimed 4096 implementations; all 16777216 entries referenced in FP64; "
                     "CPU oracle spotchecks="
                  << reference.cpu_checked_elements << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}

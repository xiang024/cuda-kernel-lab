#include "gemm.hpp"
#include "gemm_validation.hpp"
#include "gpu_resources.cuh"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cuda_lab;

namespace {
struct Options {
    std::size_t m = 0, n = 0, k = 0;
    int warmup = 5, iterations = 20;
    std::string csv = "results/gemm/phase1_baseline.csv";
};

std::size_t parse_integer(const std::string& value) {
    std::size_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size())
        throw std::invalid_argument("Invalid unsigned integer: " + value);
    return parsed;
}

Options parse_options(int argc, char** argv) {
    Options options;
    bool has_m = false, has_n = false, has_k = false;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "Usage: gemm_benchmark [--m M --n N --k K] [--warmup W] [--iterations I] [--csv PATH]\n"
                         "Without dimensions: 256,512,1024,2048,4096 square and 257x509x131 rectangular.\n"
                         "Defaults: W=5, I=20; W may be zero, I must be >=2. CSV is overwritten.\n";
            std::exit(0);
        }
        if (++i == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[i];
        if (key == "--csv") { options.csv = value; continue; }
        const auto number = parse_integer(value);
        if (key == "--m") { options.m = number; has_m = true; }
        else if (key == "--n") { options.n = number; has_n = true; }
        else if (key == "--k") { options.k = number; has_k = true; }
        else if (key == "--warmup" || key == "--iterations") {
            if (number > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument("Iteration count exceeds int range");
            if (key == "--warmup") options.warmup = static_cast<int>(number);
            else options.iterations = static_cast<int>(number);
        } else throw std::invalid_argument("Unknown option: " + key);
    }
    if (has_m || has_n || has_k) {
        if (!(has_m && has_n && has_k)) throw std::invalid_argument("Specify all of --m, --n, --k");
        GemmShape{options.m, options.n, options.k}.validate();
    }
    if (options.iterations < 2) throw std::invalid_argument("Use at least two timed iterations");
    return options;
}

struct Timing {
    double median, q25, q75, minimum, maximum;
};

template <typename Launch>
Timing measure(Launch launch, cudaStream_t stream, int warmup, int iterations) {
    CudaEvent start, stop;
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventRecord(start.get(), stream));
        launch();
        CUDA_CHECK(cudaEventRecord(stop.get(), stream));
        CUDA_CHECK(cudaEventSynchronize(stop.get()));
        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start.get(), stop.get()));
        if (!(milliseconds > 0) || !std::isfinite(milliseconds))
            throw std::runtime_error("Invalid event timing");
        samples.push_back(milliseconds);
    }
    std::sort(samples.begin(), samples.end());
    const auto quantile = [&](double fraction) {
        const double index = fraction * (samples.size() - 1);
        const auto lower = static_cast<std::size_t>(index);
        const auto upper = std::min(lower + 1, samples.size() - 1);
        return samples[lower] + (index - lower) * (samples[upper] - samples[lower]);
    };
    const Timing timing{quantile(0.5), quantile(0.25), quantile(0.75), samples.front(), samples.back()};
    stop.close(); start.close();
    return timing;
}

struct Result {
    std::string kernel;
    Timing timing;
    ErrorReport error;
};

void run_shape(GemmShape shape, const Options& options, const cudaDeviceProp& gpu,
               int driver, int runtime, CublasGemm& cublas, cudaStream_t stream,
               std::ofstream& csv) {
    shape.validate();
    std::vector<float> a(shape.a_elements()), b(shape.b_elements());
    fill_random(a, kGemmSeed);
    fill_random(b, kGemmSeed + 1);
    // Avoid cubic CPU work above 256^3 scalar products (without overflow).
    const bool full = shape.c_elements() <= 16777216u / shape.k;
    const auto reference = make_reference(a, b, shape, full);
    DeviceBuffer<float> da(a.size()), db(b.size()), dc(shape.c_elements());
    CUDA_CHECK(cudaMemcpyAsync(da.data(), a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(db.data(), b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> naive_output(shape.c_elements()), cublas_output(shape.c_elements());
    std::vector<Result> results;
    for (const bool use_cublas : {false, true}) {
        auto launch = [&] {
            if (use_cublas) cublas(da.data(), db.data(), dc.data(), shape);
            else gemm_naive(da.data(), db.data(), dc.data(), shape, stream);
        };
        auto& output = use_cublas ? cublas_output : naive_output;
        CUDA_CHECK(cudaMemsetAsync(dc.data(), 0xff, output.size() * sizeof(float), stream));
        // Also verify a pre-timing execution; all validation stays outside events.
        launch();
        CUDA_CHECK(cudaMemcpyAsync(output.data(), dc.data(), output.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!compare_reference(output, reference, shape).passed)
            throw std::runtime_error("Pre-timing GEMM verification failed");
        const Timing timing = measure(launch, stream, options.warmup, options.iterations);
        CUDA_CHECK(cudaMemcpyAsync(output.data(), dc.data(), output.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        results.push_back({use_cublas ? "cublas" : "naive", timing,
                           compare_reference(output, reference, shape)});
    }
    const auto crosscheck = compare_gpu_outputs(naive_output, cublas_output, shape);
    bool passed = crosscheck.passed;
    const double operations = 2.0 * static_cast<double>(shape.m) * shape.n * shape.k;
    const double cublas_ms = results[1].timing.median;
    for (const auto& result : results) {
        const auto& t = result.timing;
        const auto& e = result.error;
        const bool correct = e.passed && crosscheck.passed;
        passed = passed && correct;
        const double gflops = operations / (t.median * 1e6);
        const double relative_performance = cublas_ms / t.median;
        csv << result.kernel << ',' << shape.m << ',' << shape.n << ',' << shape.k
            << ",fp32_no_tf32," << (result.kernel == "naive" ? "16,16" : "NA,NA")
            << ',' << options.warmup << ',' << options.iterations << ',' << t.median
            << ',' << t.q75 - t.q25 << ',' << t.q25 << ',' << t.q75 << ',' << t.minimum << ',' << t.maximum
            << ',' << gflops << ',' << relative_performance << ',' << e.max_absolute_error
            << ',' << e.relative_frobenius_error << ',' << e.absolute_tolerance << ',' << e.relative_tolerance
            << ',' << (correct ? "PASS" : "FAIL") << ',' << reference.scope << ',' << reference.indices.size()
            << ',' << crosscheck.max_absolute_error << ',' << crosscheck.relative_frobenius_error
            << ',' << (crosscheck.passed ? "PASS" : "FAIL") << ',' << kGemmSeed
            << ",\"" << gpu.name << "\"," << gpu.major << '.' << gpu.minor
            << ',' << driver << ',' << runtime << ',' << cublas.version()
            << ',' << CUDA_LAB_NVCC_VERSION << ',' << CUDA_LAB_HOST_VERSION
            << ',' << CUDA_LAB_BUILD_TYPE << ",\"" << CUDA_LAB_ARCHITECTURES << "\"\n";
        std::cout << result.kernel << " M=" << shape.m << " N=" << shape.n << " K=" << shape.k
                  << " median_ms=" << t.median << " iqr_ms=" << t.q75 - t.q25
                  << " GFLOPS=" << gflops << " relative_to_cublas=" << relative_performance
                  << ' ' << reference.scope << " samples=" << reference.indices.size()
                  << ' ' << describe(e) << '\n';
    }
    csv.flush();
    std::cout << "Full GPU output cross-check: " << describe(crosscheck) << std::endl;
    dc.release(); db.release(); da.release();
    if (!passed) throw std::runtime_error("Post-timing GEMM verification failed; CSV contains FAIL");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_options(argc, argv);
        std::vector<GemmShape> shapes;
        if (options.m) shapes.push_back({options.m, options.n, options.k});
        else {
            for (const std::size_t size : {256u, 512u, 1024u, 2048u, 4096u}) shapes.push_back({size, size, size});
            shapes.push_back({257, 509, 131});
        }
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp gpu{};
        CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
        int driver = 0, runtime = 0;
        CUDA_CHECK(cudaDriverGetVersion(&driver));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
        CudaStream stream;
        CublasGemm cublas(stream.get());
        const std::filesystem::path path(options.csv);
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
        std::ofstream csv;
        csv.exceptions(std::ios::failbit | std::ios::badbit);
        csv.open(path);
        csv << std::setprecision(10);
        csv << "kernel,M,N,K,precision_mode,block_x,block_y,warmup,timed_iterations,median_ms,iqr_ms,q25_ms,q75_ms,min_ms,max_ms,gflops,relative_to_cublas,max_absolute_error,relative_frobenius_error,absolute_tolerance,relative_tolerance,correctness,reference_scope,reference_elements,gpu_cross_max_absolute_error,gpu_cross_relative_frobenius_error,gpu_cross_correctness,seed,gpu_model,compute_capability,cuda_driver_api,cuda_runtime,cublas_version,nvcc_version,host_compiler_version,build_type,cuda_architectures\n";
        std::cout << "GPU: " << gpu.name << " CUDA runtime=" << runtime << " driver API=" << driver
                  << " cuBLAS=" << cublas.version() << " FP32_PEDANTIC (TF32 disabled)\n";
        for (const auto shape : shapes) run_shape(shape, options, gpu, driver, runtime, cublas, stream.get(), csv);
        csv.close();
        cublas.close(); stream.close();
        std::cout << "Results written to " << options.csv << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

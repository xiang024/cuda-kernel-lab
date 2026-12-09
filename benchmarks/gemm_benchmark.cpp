#include "gemm.hpp"
#include "gemm_kernels.hpp"
#include "gemm_test_utils.cuh"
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
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cuda_lab;

namespace {

struct Options {
    std::size_t m = 0;
    std::size_t n = 0;
    std::size_t k = 0;
    int warmup = 5;
    int iterations = 20;
    std::string csv = "results/gemm/local_benchmark.csv";
    std::vector<std::string> kernels{"naive", "cublas"};
    bool phase2_suite = false;
};

std::size_t parse_integer(const std::string& value) {
    std::size_t parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size()) {
        throw std::invalid_argument("Invalid unsigned integer: " + value);
    }
    return parsed;
}

Options parse_options(int argc, char** argv) {
    Options options;
    bool has_m = false;
    bool has_n = false;
    bool has_k = false;

    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--list-kernels") {
            for (const auto& kernel : gemm_kernels()) {
                std::cout << kernel.name << " stage=" << kernel.stage << " tile=" << kernel.tile_m
                          << 'x' << kernel.tile_n << 'x' << kernel.tile_k
                          << " block=" << kernel.block_x << 'x' << kernel.block_y << '\n';
            }
            std::cout << "cublas stage=baseline FP32_PEDANTIC\n";
            std::exit(0);
        }
        if (key == "--phase2-suite") {
            options.phase2_suite = true;
            continue;
        }
        if (key == "--help") {
            std::cout << "Usage: gemm_benchmark [--m M --n N --k K] [--warmup W] [--iterations I] "
                         "[--csv PATH] [--kernels all|NAME,...] [--phase2-suite] [--list-kernels]\n"
                         "Without dimensions: 256,512,1024,2048,4096 square and 257x509x131 "
                         "rectangular.\n"
                         "Defaults: W=5, I=20; W may be zero, I must be >=2. CSV is overwritten.\n";
            std::exit(0);
        }
        if (++i == argc) {
            throw std::invalid_argument("Missing value for " + key);
        }
        const std::string value = argv[i];
        if (key == "--csv") {
            options.csv = value;
            continue;
        }
        if (key == "--kernels") {
            options.kernels.clear();
            if (value == "all") {
                for (const auto& kernel : gemm_kernels()) {
                    options.kernels.push_back(kernel.name);
                }
                options.kernels.push_back("cublas");
            } else {
                std::istringstream names(value);
                std::string name;
                while (std::getline(names, name, ',')) {
                    if (name != "cublas") {
                        (void)find_gemm_kernel(name);
                    }
                    options.kernels.push_back(name);
                }
                // Every benchmark comparison remeasures both baselines.
                for (const std::string baseline_name : {"naive", "cublas"}) {
                    if (std::find(options.kernels.begin(), options.kernels.end(), baseline_name) ==
                        options.kernels.end()) {
                        options.kernels.push_back(baseline_name);
                    }
                }
            }
            const std::set<std::string> unique(options.kernels.begin(), options.kernels.end());
            if (unique.size() != options.kernels.size()) {
                throw std::invalid_argument("Duplicate kernel name");
            }
            continue;
        }

        const auto number = parse_integer(value);
        if (key == "--m") {
            options.m = number;
            has_m = true;
        } else if (key == "--n") {
            options.n = number;
            has_n = true;
        } else if (key == "--k") {
            options.k = number;
            has_k = true;
        } else if (key == "--warmup" || key == "--iterations") {
            if (number > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("Iteration count exceeds int range");
            }
            if (key == "--warmup") {
                options.warmup = static_cast<int>(number);
            } else {
                options.iterations = static_cast<int>(number);
            }
        } else {
            throw std::invalid_argument("Unknown option: " + key);
        }
    }

    if (has_m || has_n || has_k) {
        if (!(has_m && has_n && has_k)) {
            throw std::invalid_argument("Specify all of --m, --n, --k");
        }
        GemmShape{options.m, options.n, options.k}.validate();
    }
    if (options.iterations < 2) {
        throw std::invalid_argument("Use at least two timed iterations");
    }
    return options;
}

struct Timing {
    double median;
    double q25;
    double q75;
    double minimum;
    double maximum;
    std::vector<float> samples;
};

template <typename Launch, typename Prepare>
Timing measure(Launch launch, Prepare prepare, cudaStream_t stream, int warmup, int iterations) {
    CudaEvent start;
    CudaEvent stop;
    for (int i = 0; i < warmup; ++i) {
        prepare();
        launch();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        prepare();
        CUDA_CHECK(cudaEventRecord(start.get(), stream));
        launch();
        CUDA_CHECK(cudaEventRecord(stop.get(), stream));
        CUDA_CHECK(cudaEventSynchronize(stop.get()));
        float milliseconds = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start.get(), stop.get()));
        if (!(milliseconds > 0.0f) || !std::isfinite(milliseconds)) {
            throw std::runtime_error("Invalid event timing");
        }
        samples.push_back(milliseconds);
    }

    const auto raw_samples = samples;
    std::sort(samples.begin(), samples.end());
    const auto quantile = [&](double fraction) {
        const double index = fraction * (samples.size() - 1);
        const auto lower = static_cast<std::size_t>(index);
        const auto upper = std::min(lower + 1, samples.size() - 1);
        return samples[lower] + (index - lower) * (samples[upper] - samples[lower]);
    };

    const Timing timing{quantile(0.5), quantile(0.25), quantile(0.75),
                        samples.front(), samples.back(), raw_samples};
    stop.close();
    start.close();
    return timing;
}

struct Result {
    std::string kernel;
    Timing timing;
    ErrorReport error;
    ErrorReport crosscheck;
};

void run_shape(GemmShape shape, const Options& options, const cudaDeviceProp& gpu,
               int driver, int runtime, CublasGemm& cublas, cudaStream_t stream,
               std::ofstream& csv) {
    shape.validate();
    std::vector<float> a(shape.a_elements());
    std::vector<float> b(shape.b_elements());
    fill_random(a, kGemmSeed);
    fill_random(b, kGemmSeed + 1);

    // Avoid cubic CPU work above 256^3 scalar products (without overflow).
    const bool full = shape.c_elements() <= 16777216u / shape.k;
    const auto reference = make_reference(a, b, shape, full);

    GuardedDeviceBuffer da(a.size());
    GuardedDeviceBuffer db(b.size());
    GuardedDeviceBuffer dc(shape.c_elements());
    da.reset(stream);
    db.reset(stream);
    dc.reset(stream);

    CUDA_CHECK(cudaMemcpyAsync(da.data(), a.data(), a.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(db.data(), b.data(), b.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> output(shape.c_elements());
    std::vector<float> baseline(shape.c_elements());
    dc.poison(stream);
    cublas(da.data(), db.data(), dc.data(), shape);
    CUDA_CHECK(cudaMemcpyAsync(baseline.data(), dc.data(), baseline.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!compare_reference(baseline, reference, shape).passed) {
        throw std::runtime_error("cuBLAS oracle verification failed");
    }

    auto order = options.kernels;
    // Deterministic shuffled order reduces systematic first/last implementation bias.
    std::mt19937 order_generator(kGemmSeed);
    for (std::size_t i = order.size(); i > 1; --i) {
        std::swap(order[i - 1], order[order_generator() % i]);
    }

    std::vector<Result> results;
    for (const auto& name : order) {
        const auto function = (name == "cublas") ? nullptr : find_gemm_kernel(name).launch;
        auto launch = [&] {
            if (name == "cublas") {
                cublas(da.data(), db.data(), dc.data(), shape);
            } else {
                function(da.data(), db.data(), dc.data(), shape, stream);
            }
        };

        dc.poison(stream);
        launch();
        CUDA_CHECK(cudaMemcpyAsync(output.data(), dc.data(), output.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!compare_reference(output, reference, shape).passed ||
            !compare_gpu_outputs(output, baseline, shape, reference).passed) {
            throw std::runtime_error("Pre-timing verification failed: " + name);
        }

        const Timing timing = measure(launch, [&] { dc.poison(stream); }, stream,
                                      options.warmup, options.iterations);
        CUDA_CHECK(cudaMemcpyAsync(output.data(), dc.data(), output.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        da.check_guards(stream);
        db.check_guards(stream);
        dc.check_guards(stream);

        const auto timed_error = compare_reference(output, reference, shape);
        if (!timed_error.passed) {
            throw std::runtime_error("Final timed output failed validation v2: " + name);
        }
        results.push_back(
            {name, timing, timed_error, compare_gpu_outputs(output, baseline, shape, reference)});
        std::cout << "Measured " << name << " M=" << shape.m << " N=" << shape.n
                  << " K=" << shape.k << " median_ms=" << timing.median << ' '
                  << describe(results.back().error) << std::endl;
    }

    double cublas_ms = 0.0;
    double naive_ms = 0.0;
    for (const auto& r : results) {
        if (r.kernel == "naive") {
            naive_ms = r.timing.median;
        }
        if (r.kernel == "cublas") {
            cublas_ms = r.timing.median;
        }
    }

    const double operations = 2.0 * static_cast<double>(shape.m) * shape.n * shape.k;
    bool passed = true;
    for (const auto& name : options.kernels) {
        const auto& result = *std::find_if(results.begin(), results.end(),
                                           [&](const Result& r) { return r.kernel == name; });
        const auto& t = result.timing;
        const auto& e = result.error;
        const auto& cross = result.crosscheck;
        const bool correct = e.passed && cross.passed;
        passed = passed && correct;

        const bool is_cublas = (name == "cublas");
        const auto* info = is_cublas ? nullptr : &find_gemm_kernel(name);
        const std::string execution_path =
            is_cublas ? "library"
                      : (!info->vectorized
                             ? "scalar"
                             : (gemm_vector_eligible(da.data(), db.data(), shape)
                                    ? "float4"
                                    : "scalar_fallback"));
        const double gflops = operations / (t.median * 1e6);

        csv << name << ',' << shape.m << ',' << shape.n << ',' << shape.k << ",fp32_no_tf32,"
            << (info ? std::to_string(info->block_x) : "NA") << ','
            << (info ? std::to_string(info->block_y) : "NA") << ',' << options.warmup << ','
            << options.iterations << ',' << t.median << ',' << (t.q75 - t.q25) << ',' << t.q25
            << ',' << t.q75 << ',' << t.minimum << ',' << t.maximum << ',' << gflops << ','
            << (cublas_ms / t.median) << ',' << e.max_absolute_error << ','
            << e.relative_frobenius_error << ',' << e.absolute_tolerance << ','
            << e.relative_tolerance << ',' << (correct ? "PASS" : "FAIL") << ',' << reference.scope
            << ',' << reference.values.size() << ',' << cross.max_absolute_error << ','
            << cross.relative_frobenius_error << ',' << (cross.passed ? "PASS" : "FAIL") << ','
            << kGemmSeed << ",\"" << gpu.name << "\"," << gpu.major << '.' << gpu.minor << ','
            << driver << ',' << runtime << ',' << cublas.version() << ',' << CUDA_LAB_NVCC_VERSION
            << ',' << CUDA_LAB_HOST_VERSION << ',' << CUDA_LAB_BUILD_TYPE << ",\""
            << CUDA_LAB_ARCHITECTURES << "\"," << (info ? info->stage : "baseline") << ','
            << execution_path << ',' << (info ? info->tile_m : 0) << ','
            << (info ? info->tile_n : 0) << ',' << (info ? info->tile_k : 0) << ','
            << (info ? info->thread_m : 0) << ',' << (info ? info->thread_n : 0) << ','
            << (gflops / 1000.0) << ',' << (naive_ms / t.median) << ','
            << (100.0 * cublas_ms / t.median) << ",\"";
        for (std::size_t i = 0; i < t.samples.size(); ++i) {
            if (i) {
                csv << ';';
            }
            csv << t.samples[i];
        }
        csv << "\"," << kValidationMethod << ',' << reference.cpu_checked_elements << ','
            << e.compared_elements << ',' << e.violating_elements << ','
            << cross.bitwise_mismatches << ",poison_before_each_launch_outside_events\n";
    }

    csv.flush();
    std::cout << "All selected implementations verified against CPU and full cuBLAS output."
              << std::endl;
    dc.release();
    db.release();
    da.release();
    if (!passed) {
        throw std::runtime_error("Post-timing GEMM verification failed; CSV contains FAIL");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_options(argc, argv);
        std::vector<GemmShape> shapes;
        if (options.m) {
            shapes.push_back({options.m, options.n, options.k});
        } else {
            for (const std::size_t size : {256u, 512u, 1024u, 2048u, 4096u}) {
                shapes.push_back({size, size, size});
            }
            shapes.push_back({257, 509, 131});
            if (options.phase2_suite) {
                shapes.push_back({512, 1024, 256});
                shapes.push_back({1000, 769, 513});
            }
        }

        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp gpu{};
        CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
        int driver = 0;
        int runtime = 0;
        CUDA_CHECK(cudaDriverGetVersion(&driver));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime));

        CudaStream stream;
        CublasGemm cublas(stream.get());

        const std::filesystem::path path(options.csv);
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream csv;
        csv.exceptions(std::ios::failbit | std::ios::badbit);
        csv.open(path);
        csv << std::setprecision(10);
        csv << "kernel,M,N,K,precision_mode,block_x,block_y,warmup,timed_iterations,median_ms,"
               "iqr_ms,q25_ms,q75_ms,min_ms,max_ms,gflops,relative_to_cublas,max_absolute_error,"
               "relative_frobenius_error,absolute_tolerance,relative_tolerance,correctness,"
               "reference_scope,reference_elements,gpu_cross_max_absolute_error,"
               "gpu_cross_relative_frobenius_error,gpu_cross_correctness,seed,gpu_model,"
               "compute_capability,cuda_driver_api,cuda_runtime,cublas_version,nvcc_version,"
               "host_compiler_version,build_type,cuda_architectures,stage,execution_path,tile_m,"
               "tile_n,tile_k,thread_m,thread_n,tflops,speedup_over_naive,cublas_percent,raw_ms,"
               "validation_method,cpu_reference_elements,compared_elements,element_failures,"
               "gpu_bitwise_mismatches,output_initialization\n";

        std::cout << "GPU: " << gpu.name << " CUDA runtime=" << runtime << " driver API=" << driver
                  << " cuBLAS=" << cublas.version() << " FP32_PEDANTIC (TF32 disabled)\n";
        for (const auto shape : shapes) {
            run_shape(shape, options, gpu, driver, runtime, cublas, stream.get(), csv);
        }

        csv.close();
        cublas.close();
        stream.close();
        std::cout << "Results written to " << options.csv << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

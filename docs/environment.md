# Phase 0 environment and validation record

Verified locally on 2026-11-29 (Europe/Paris). No system packages were installed
and no driver configuration was changed.

## Verified configuration

| Component | Actual local result | Verification |
| --- | --- | --- |
| OS | Ubuntu 22.04.5 LTS | `/etc/os-release` |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU | `nvidia-smi`, CUDA device properties |
| Architecture target | Blackwell, compute capability 12.0, `sm_120` | capability reported by driver and runtime; `nvcc --list-gpu-code` includes `sm_120` |
| GPU memory reported by NVIDIA-SMI | 12227 MiB | `nvidia-smi` query |
| Global memory reported by CUDA runtime | 12318081024 bytes (11747.4375 MiB) | `cudaGetDeviceProperties` |
| NVIDIA driver | 580.126.09 | `nvidia-smi`, `/proc/driver/nvidia/version` |
| CUDA toolkit / NVCC | 13.0 / 13.0.88 | `nvcc --version`, CMake detection |
| CUDA driver API / runtime versions | 13000 / 13000 (13.0) | `cudaDriverGetVersion`, `cudaRuntimeGetVersion` |
| GCC / G++ | 11.4.0 / 11.4.0 | compiler version commands and CMake |
| CMake | 3.31.11 | `cmake --version` |
| Python | 3.10.12 | `python3 --version` |
| Nsight Compute | 2025.3.1.0 | `ncu --version` |
| Nsight Systems | 2025.3.2.474-253236389321v0 | `nsys --version` |
| Compute Sanitizer | 2025.3.1.0 | `compute-sanitizer --version` |
| cuBLAS header | `/usr/local/cuda-13.0/include/cublas_v2.h` exists | file inspection and CMake compile check |
| cuBLAS library | `/usr/local/cuda-13.0/lib64/libcublas.so` (major version 13) | loader cache, symlink inspection, CMake compile/link check |

The two memory reports are recorded as returned by their respective APIs. Their
values differ; the cause has not been established, and no benchmark assumes that
all NVIDIA-SMI-reported memory can be allocated by an application.

Toolkit root: `/usr/local/cuda-13.0`. Its `bin` directory is absent from the
default `PATH`, so bare `nvcc`, `ncu`, and `compute-sanitizer` commands initially
failed. Absolute paths work. No persistent shell settings were changed.

## Reproduction commands

Run these commands from the repository root:

```bash
cat /etc/os-release
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
gcc --version
g++ --version
cmake --version
python3 --version
/usr/local/cuda-13.0/bin/nvcc --version
/usr/local/cuda-13.0/bin/nvcc --list-gpu-code
/usr/local/cuda-13.0/bin/ncu --version
nsys --version
/usr/local/cuda-13.0/bin/compute-sanitizer --version
ldconfig -p | rg 'cublas|cudart|libcuda'

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build --parallel
./build/cuda_smoke_test
ctest --test-dir build --output-on-failure
/usr/local/cuda-13.0/bin/compute-sanitizer \
  --tool memcheck --leak-check full --error-exitcode 1 \
  ./build/cuda_smoke_test
```

The architecture override was also configured successfully in a separate directory:

```bash
cmake -S . -B build-arch-check \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0 \
  -DCMAKE_CUDA_ARCHITECTURES=120-real
```

This override check only configured the project. The built and executed test
uses the default architecture `120`.

## Actual build and correctness results

- Release configuration and build succeeded (exit code 0).
- Generated CUDA flags include `-O3 -DNDEBUG -std=c++17` and
  `--generate-code=arch=compute_120,code=[compute_120,sm_120]`.
- CMake found toolkit version `13.0.88`, imported target `CUDA::cublas`, and
  `/usr/local/cuda-13.0/lib64/libcublas.so`.
- `CUDA_LAB_CUBLAS_LINKS` succeeded: a C++17 probe included `cublas_v2.h` and
  linked a call to `cublasGetStatusString`. This is a compile/link check,
  not a cuBLAS runtime or GEMM test.
- Direct smoke test execution succeeded (exit code 0), with seed `2026`:

```text
PASS N=1 blocks=1 threads=256 max_absolute_error=0
PASS N=255 blocks=1 threads=256 max_absolute_error=0
PASS N=256 blocks=1 threads=256 max_absolute_error=0
PASS N=257 blocks=2 threads=256 max_absolute_error=0
PASS N=1000003 blocks=3907 threads=256 max_absolute_error=0
All vector addition smoke tests passed.
```

CTest returned exit code 0:

```text
1/1 Test #1: cuda_smoke_test ..................   Passed    0.35 sec
100% tests passed, 0 tests failed out of 1
```

The CTest duration above is harness wall time, not a GPU kernel benchmark.

## Actual Compute Sanitizer results

The memcheck command above returned exit code 0. All five cases passed under
instrumentation, followed by:

```text
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
```

## Execution restrictions and limitations

Inside the development sandbox, `/dev/nvidia*` was unavailable and `nvidia-smi`
could not communicate with the driver. The direct test returned exit code 1
with `cudaGetDeviceCount: no CUDA-capable device is detected`; CTest returned
exit code 8; memcheck returned exit code 255 with
`Target application terminated before first instrumented API call`.
After permission was granted, the same GPU query and test commands passed
outside the sandbox. These initial failures are environment access restrictions;
the successful results above are from actual GPU execution outside the sandbox.

The smoke test selects device 0 and exercises five fixed positive lengths.
It does not expose a general vector API, test empty vectors or very large
allocations, or benchmark performance. Nsight tools were version-checked but
no profiling was performed. cuBLAS runtime operations and later project phases
remain outside Phase 0. No unresolved build, correctness, or memcheck errors
remain in the GPU-accessible environment.

## Substantial AI-assisted implementation decisions

- Preserved the existing README title and project description; added Phase 0
  documentation without changing the project's intended long-term direction.
- Kept one FP32 vector-add kernel and a small reusable CUDA error/allocation
  utility. Used RAII for exception cleanup and checked explicit normal-path
  releases so cleanup errors fail the test.
- Chose 256 threads per block, ceiling division for the grid, and a bounds guard
  to cover non-divisible lengths without reading or writing outside allocations.
- Used a fixed Mersenne Twister seed and bounded multiples of one eighth.
  Both inputs and sums are exactly representable in FP32, allowing strict
  elementwise comparison with a CPU reference and explicit non-finite rejection.
- Checked launch status immediately and synchronized before copying results
  so both launch and asynchronous execution failures are reported.
- Set architecture `120` only when the user has not specified
  `CMAKE_CUDA_ARCHITECTURES`, before CUDA compiler initialization.
- Verified cuBLAS by CMake target detection and a header/symbol compile/link
  probe, without adding a cuBLAS dependency to the vector-add executable.
- Collected correctness and memory-safety results only. Future timing must use
  CUDA events, separate transfers, and compare equivalent computation modes.

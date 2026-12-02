# cuda-kernel-lab

Progressive FP32 CUDA GEMM and parallel reduction on an NVIDIA Blackwell laptop GPU,
with independent CPU validation and reproducible performance experiments.

Parallel reduction includes four selectable custom FP32 kernels plus CUB.
The [numerical validation archive](results/reduction/validation/20261202T193959_202945Z/summary.json)
passed 22 checks: 677 numerical comparisons, CTest 5/5 and 20 sanitizer runs;
573 direct cases matched the once-rounded FP64 reference bits. On approximately
1-GiB inputs, three-session per-length medians were 98.84%-99.05% of CUB
throughput (observed envelope 97.71%-99.17%). The separate initial five-variant
64-MiB result was 89.36%. These operation-throughput observations are not a
stable-performance guarantee or measured DRAM bandwidth.

| Reduction documentation | Contents |
| --- | --- |
| [Design and usage](docs/reduction.md) | Kernels, APIs, numerical criteria and unified benchmark commands |
| [Performance results](docs/reduction_results.md) | Separate cohorts, full tables, charts and offline reproduction |
| [Validation and final review](docs/reduction_validation.md) | Complete archive, repeat checks, scope and resume wording |

Use `python3 scripts/run_reduction.py` for all five variants, or add
`--variants two_stage,cub` for a selected comparison. Numerical kernels and
historical data are unchanged by this entry-point/documentation consolidation.
The user verified its selected/default modes with 2100 passing timed outputs;
see [entry-point acceptance](docs/reduction_validation.md#consolidated-runner-acceptance).
Optional float4/tuning/automatic
reduction dispatch and Phase 4 remain future work.

This independent HPC project implements 19 selectable CUDA GEMM configurations,
from a naive baseline and strided-access control through shared-memory tiling,
register tiling, float4 loads, shared-memory layout changes, warp tiling, and
software-prefetched double buffering. A persistent cuBLAS FP32 pedantic baseline
provides an equivalent-precision comparison without TF32.

## Performance record and independent audit

In the original single-session experiment on the RTX 5070 Ti Laptop GPU
(sm_120), the recorded 4096-cubed case
reached **8.485 TFLOPS**, **9.03x the same-session naive kernel**, and **81.92%
of cuBLAS FP32 pedantic throughput**, using the 128x128x32 register/shared tile.
Five independent continuous-run audit sessions subsequently measured a median
**7.98x speedup** and median paired **72.18% of cuBLAS FP32 pedantic**, with
an observed ratio range of **63.19%-93.87%**. Two sessions exceeded the initial
ratio; this does not establish stable 80%+ performance.

| Audit cohort (five complete sessions each) | Ratio median | Observed range | Conditions |
| --- | ---: | ---: | --- |
| Initial alignment diagnostic | 72.04% | 69.33%-72.38% | 16-byte guard prefix; interleaved, poisoned outputs |
| Alignment-matched interleaved | 66.42% | 63.87%-68.73% | 256-byte alignment; per-round interleaving/poisoning |
| Closest continuous-run replay | 72.18% | 63.19%-93.87% | 256-byte alignment; consecutive resident-output timings |

The first cohort's changed alignment is a documented audit confound. All cohorts,
failed attempts and retained regressions are in the
[independent audit report](docs/phase2_performance_audit.md). FP32 pedantic,
standard FP32 without FAST/TF32 conversion, default SGEMM math and explicit TF32
were reported separately. TF32 failed FP32 accuracy criteria and is not an
equivalent-precision denominator.

The following original values remain historical observations under validation
v1; finalization did not rerun performance experiments or select new winners.

The original session contains 160 measurements: 19 CUDA implementations plus
cuBLAS across eight shapes, with 10 warm-ups and 30 timed executions per row.
The following table selects the fastest custom variant for each measured shape;
selection is exploratory and not evaluated on a held-out tuning dataset.

| M x N x K | Selected variant | Median ms | IQR ms | TFLOPS | Speedup / naive | cuBLAS % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 256 x 256 x 256 | shared16 | 0.018640 | 0.001536 | 1.800 | 1.22x | 74.16 |
| 512 x 512 x 512 | bank64 | 0.049456 | 0.000312 | 5.428 | 2.96x | 58.36 |
| 1024 x 1024 x 1024 | vector64 | 0.202096 | 0.008024 | 10.626 | 6.86x | 73.01 |
| 2048 x 2048 x 2048 | bank128 | 1.794080 | 0.184928 | 9.576 | 7.55x | 59.63 |
| 4096 x 4096 x 4096 | bank128_k32 | 16.197296 | 1.123072 | 8.485 | 9.03x | 81.92 |
| 257 x 509 x 131 | reg1d64 | 0.012192 | 0.001024 | 2.811 | 1.83x | 91.86 |
| 512 x 1024 x 256 | bank64 | 0.029584 | 0.000880 | 9.074 | 5.15x | 110.44 |
| 1000 x 769 x 513 | reg2d64 | 0.108704 | 0.000128 | 7.258 | 4.93x | 72.37 |

![Same-session cuBLAS performance comparison](results/gemm/phase2/session_final/charts/cublas_percentage.svg)

These historical rows passed their original v1 verification scope. CPU metrics are complete
for the 256-cubed benchmark and sampled over 128 outputs for larger cases;
every GPU output was also compared numerically with the complete cuBLAS output.
Those checks did not measure bitwise output identity and are not retroactively
certified by validation v2. Current validation uses a complete FP64 reference;
see [validation_v2.md](docs/validation_v2.md).
The 110.44% rectangular result is an observation for that shape, not a general
claim of outperforming cuBLAS. Dynamic clocks and laptop load affect timings.

- [Complete comparison tables and numerical errors](docs/gemm_optimization_results.md)
- [Canonical CSV with raw timing samples](results/gemm/phase2/session_final/all_variants.csv)
- [Square throughput chart](results/gemm/phase2/session_final/charts/square_throughput.svg)
- [4096 latency and IQR chart](results/gemm/phase2/session_final/charts/latency_4096.svg)
- [Design, retained regressions, and limitations](docs/gemm_optimization.md)

## Build

Requirements: CMake 3.24+, C++17 host compiler, CUDA C++17 toolkit with cuBLAS and CUB,
and an accessible compatible NVIDIA GPU. The locally validated toolchain is
Ubuntu 22.04.5, GCC 11.4, CUDA 13.0 / NVCC 13.0.88, and driver 580.126.09.
The analysis script additionally uses the existing Python matplotlib/NumPy
installation. No script installs packages or changes GPU/system settings.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build --parallel
```

The default architecture is `120`, emitting sm_120 code and compute_120 PTX.
Override with `-DCMAKE_CUDA_ARCHITECTURES=120-real` or another supported target.
Both C++ and CUDA use C++17 with extensions disabled. GPU execution requires
actual device access; the development sandbox does not expose the GPU.

## Test and select kernels

```bash
ctest --test-dir build --output-on-failure
./build/gemm_benchmark --list-kernels
./build/gemm_optimized_test --kernel bank128_k32
python3 scripts/validate_phase2.py --sanitizers --large \
  --output results/gemm/phase2_finalization/my_validation_v2
```

Final validation v2: **CTest 4/4**, **399 complete FP64 CPU-reference optimized
comparisons**, **29 fault-injection regressions**, and zero memcheck/racecheck/
synccheck findings. A separate **untimed** 4096-cubed check verified all 20
implementations against every FP64 device-reference entry, with independent CPU
oracle spot checks. All 19 CUDA outputs were bitwise identical to the pedantic
output in that new check; historical zero numeric errors did not record bits.

The confirmed unsampled-corruption hole is fixed: elementwise checks are
mandatory, reference values remain FP64, and per-entry bounds use the actual
absolute product sums and a deterministic FP32 forward-error model. The existing
1e-4 Frobenius cap is additional and cannot rescue a local failure. Output NaN
sentinels, exact guard canaries and 256-byte alignment detect missing writes,
stale values and allocation-boundary damage. Deliberate misalignment is retained
only in fallback tests.

New logs: [phase2_finalization/validation_v2](results/gemm/phase2_finalization/validation_v2/).
Old logs and audit artifacts are preserved. The complete derivation, scope,
regressions and limitations are in [validation_v2.md](docs/validation_v2.md).

```bash
# Explicit selection; fresh naive and cuBLAS timings are included automatically.
./build/gemm_benchmark --kernels bank128_k32 --m 4096 --n 4096 --k 4096 \
  --warmup 10 --iterations 30 --csv build/custom_gemm.csv

# All variants, eight benchmark shapes, environment hashes and continuous telemetry.
# Select a new output directory: saved sessions are never silently overwritten.
python3 scripts/run_phase2.py --output results/gemm/phase2/my_session
python3 scripts/analyze_phase2.py --session results/gemm/phase2/my_session \
  --output results/gemm/phase2/my_session_analysis
```

Future benchmark CSVs identify `fp32_forward_v2_full`, full reference coverage,
CPU coverage and bitwise mismatch counts. Complete FP64 device reference work
and per-launch output poisoning occur outside event intervals; these can change
cache/thermal conditions relative to v1. No new timing claim is made by this
finalization. Analysis writes to a fresh directory rather than rewriting old
charts/tables.

Timings use CUDA events and exclude allocation, transfers, reference work,
and handle/event creation. Results include median, IQR, GFLOPS/TFLOPS, speedup,
precision, verification scope, execution path, configuration, and all raw samples.
The runner writes separate CSVs for each stage using the same-session baseline
rows, samples GPU telemetry, and records source/environment hashes. Project GPU
scripts share an advisory lock; avoid other GPU work during measurements.
Vector variants safely fall back to scalar loads for unaligned pointers/strides.
The default standalone benchmark output is `results/gemm/local_benchmark.csv`;
original Phase 1 results are preserved and checksummed by the runner.

## Profiling status

Nsight Compute was attempted with memory, occupancy, scheduler, warp-stall,
source-counter and launch sections, but the installed driver denied performance
counter access (`ERR_NVGPUCTRPERM`). No permissions or clocks were changed.
The logs and exact command are in [profiling](results/gemm/phase2/profiling/).
Actual static register/shared-memory usage is saved in
[compiler_resources.txt](results/gemm/phase2/compiler_resources.txt); it does
not establish achieved occupancy, cache hit rates, bank conflicts, or warp stalls.

```bash
# May return exit code 2 if performance counters remain inaccessible.
python3 scripts/profile_phase2.py
```

## Project structure and roadmap

- `include/`: GEMM/reduction APIs, validation, variant registry and CUDA resource owners.
- `src/`: CPU references, CUDA GEMM/reduction variants and cuBLAS/CUB wrappers.
- `tests/`: CUDA smoke test, GEMM correctness suites and reduction validation.
- `benchmarks/`: configurable CUDA-event GEMM and reduction benchmarks.
- `scripts/`: validation, benchmark/telemetry capture, chart export, and profiling.
- `results/gemm/`: original Phase 1 records and separate Phase 2 experiments.
- `results/reduction/`: stage histories, validation, analysis and a compressed pre-consolidation source bundle.
- `docs/`: mathematical explanation, numerical policy, full results, and limitations.

Phases 0-3 core implementations and declared validation are complete. Softmax,
Attention, mixed precision and Tensor Cores remain future work. The current
project focuses on reproducible FP32 GEMM and reduction. Slower meaningful variants are retained;
an explicitly invalid overlapping experiment is excluded from all claims.

See [AGENTS.md](AGENTS.md), the [Phase 0 environment](docs/environment.md),
[Phase 1 foundation](docs/gemm_baseline.md), and [resume summary](docs/resume_summary.md).

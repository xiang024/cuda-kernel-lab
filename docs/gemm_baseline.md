# Phase 1: GEMM foundation

> Historical Phase 1 record: the results below used validation v1. Current production validation is [v2](validation_v2.md); historical PASS/scopes are not retroactively changed.

Implemented and validated on 2026-11-29. Phase 0 remains functional. No packages,
drivers, power limits, application clocks, or other system-wide settings were
changed. Phase 2 has not started.

## Preliminary review and changes to existing code

- Reviewed CMake, `cuda_utils.cuh`, the vector-add smoke test, README, and the
  Phase 0 environment record before making changes. The original smoke test
  already checks launches, asynchronous errors, results, and normal-path frees.
  Its exactly representable inputs justify its strict zero-error requirement.
- Confirmed one allocation safety issue: `count * sizeof(T)` in `DeviceBuffer`
  could overflow. Added a pre-allocation byte-count check and explicitly reject
  zero allocations. The five existing positive-length smoke cases are unchanged.
  Host contract tests verify rejection without attempting oversized allocation.
- Kept RAII fallback cleanup diagnostics and checked explicit release on success.
  Added equivalent checked stream/event owners and a persistent cuBLAS owner.
- Existing architecture override and C++17 settings were correct and retained.
  Added the GEMM/validation libraries, test, benchmark, and public imported CUDA
  dependencies through CMake targets. The CPU oracle disables FP contraction
  under GNU/Clang; no fast-math flag is enabled.
- Updated the AGENTS scope to the user-authorized Phase 1 and the README to
  describe completed functionality. Preserved the historical Phase 0 record;
  absolute toolkit paths remain usable regardless of interactive shell PATH.

## Mathematical contract and storage

For positive dimensions M, N, K:

```text
C(i,j) = sum over p=0..K-1 of A(i,p) * B(p,j)
A index = i*K + p
B index = p*N + j
C index = i*N + j
```

All inputs and outputs are FP32, row-major, contiguous, and unbatched. This
phase implements only `C=A*B` (alpha=1, beta=0), not a general BLAS alpha/beta
interface. Pointers must be non-null, correctly allocated, and non-overlapping.
Device pointers must belong to the active CUDA device. The library checks
dimension/byte-count arithmetic, but cannot prove pointer extents or aliasing.

`GemmShape` validates all three matrix element counts and byte counts without
overflow. The CPU reference accepts positive size_t dimensions subject to those
checks and available memory. Each multiply converts both operands to double,
each accumulation is double, and only the final output is converted to float.
This is a simple scalar oracle, not an optimized CPU performance baseline.

## Naive CUDA mapping

One 16x16 block contains 256 threads. Thread `(threadIdx.x,threadIdx.y)` computes
one output column/row, with column on the x axis. The grid is
`ceil(N/16) x ceil(M/16)`. Each active thread loops over K using `fmaf` with an
FP32 accumulator. A row/column boundary check handles partial blocks.

The launcher validates shape and pointers, launches on the supplied stream
(default stream if omitted), checks launch status, and returns without a device
synchronization. Callers check asynchronous errors by synchronizing their stream
or event before using results or freeing inputs. It rejects grids beyond
`grid.x=2147483647`, `grid.y=65535` rather than truncating an integer conversion.

This kernel repeats input loads and has no explicit shared-memory reuse,
register tiling, vectorized loading, or Tensor Core path. Cache behavior and
instruction throughput can limit it; no profiler analysis was performed here.

## cuBLAS layout and precision

cuBLAS treats matrices as column-major. The same bytes of row-major A[M,K]
represent column-major A^T[K,M]. Use

```text
C^T[N,M] = B^T[N,K] * A^T[K,M]
```

The wrapper therefore swaps A/B and M/N and calls `cublasGemmEx` with
`(m,n,k)=(N,M,K)`, both operations `CUBLAS_OP_N`, and leading dimensions
`lda=N`, `ldb=K`, `ldc=N`. This needs no physical transpose or extra buffer.
The wrapper checks dimensions against the cuBLAS int interface before narrowing.

The handle is created once per test/benchmark process, bound to the same
non-default stream used by the naive kernel, and uses host scalar pointer mode.
Every cuBLAS status is checked, including setup and destruction. Exception-path
destructors report errors without throwing. The stream must outlive the handle,
and callers must synchronize before destroying resources. A handle is not
shared concurrently across host threads.

Precision is explicitly configured as `CUBLAS_PEDANTIC_MATH` and
`CUBLAS_COMPUTE_32F_PEDANTIC`, with FP32 input/output types. This excludes
reduced-precision TF32 computation. See the official
[CUDA 13.0 cuBLAS precision-mode documentation](https://docs.nvidia.com/cuda/archive/13.0.1/cublas/index.html#cublascomputetype-t).
The benchmark does not compare the naive FP32 path against a faster TF32 mode.

## Correctness and tolerance policy

The test contains 13 cases, each run on both GPU implementations:

- Random shapes (M,N,K): (1,1,1), (2,3,4), (15,17,19), (127,129,131),
  (256,256,256), (1,17,3), (3,1,5), (3,5,1).
- A zero A, a zero B, and all-negative inputs at (15,17,19).
- Left identity at (17,19,17) and right identity at (15,19,19).

Inputs use `std::mt19937` with seed 2026 for A and 2027 for B, converting 24
random bits explicitly to FP32 values in [-1,1). This avoids implementation
differences in standard distribution adapters. Every test output is compared
with the full CPU reference. Output buffers are poisoned before each kernel to
detect unwritten entries, and all output elements are scanned for NaN/Inf.
Separate host checks cover invalid dimensions, allocation overflow, null
pointers, non-finite rejection, a deliberately incorrect result, a hand-computed
rectangular product, and examples requiring double multiplication/accumulation.

For output entry (i,j), define `S_ij = sum_p |A_ip * B_pj|`, computed in double,
unit roundoff `u=2^-24`, and `gamma_K = K*u/(1-K*u)`. The entrywise absolute
error bound is

```text
bound_ij = 4*gamma_K*S_ij + 2*u*abs(C_reference_ij) + 1e-7
```

`gamma_K*S_ij` is the standard forward-error scale for FP32 FMA dot products.
The factor four is a conservative allowance for different summation orders;
the reference-rounding term and small absolute floor protect near-zero entries.
Each entry must satisfy its own bound. The reported `absolute_tolerance` is the
maximum of these bounds, not a uniform replacement for them.

The relative Frobenius error is `||C_gpu-C_reference||_F/||C_reference||_F`.
Its tolerance is the smaller of `sqrt(sum bound_ij^2)/||C_reference||_F` and
`1e-4`. The fixed 100 ppm cap is an independent accuracy requirement for this
bounded test suite: it prevents a loose worst-case bound at large K from
accepting percent-scale norm errors. It is not a universal guarantee for
arbitrarily ill-conditioned matrices. No tolerance is adjusted from observed
output errors. For an exactly zero reference, require zero norm error and report
relative error 0 (or infinity if the result is nonzero).

## Benchmark methodology

- Default suite: square dimensions 256, 512, 1024, 2048, 4096 and the
  non-divisible rectangle M=257, N=509, K=131.
- Configurable `--m`, `--n`, `--k`, `--warmup`, `--iterations`, and `--csv`.
  All three dimensions must be provided together. Warm-up may be zero and at
  least two timed iterations are required. Invalid numbers/options fail.
- Same host/device input matrices for both implementations, fixed seeds,
  equivalent FP32 precision; naive runs first and cuBLAS second for each shape.
- Allocate buffers, create the handle/events, transfer inputs, and perform a
  pre-timing validation outside measured regions. Synchronize before timing.
- Saved suite uses 5 warm-ups and 20 individually measured executions per
  implementation. Record start and stop CUDA events on the kernel's stream;
  synchronize the stop event and query elapsed milliseconds. No allocation,
  host/device copy, reference work, or handle creation is between the events.
- Report median, 25th/75th percentiles, IQR=Q75-Q25, min/max, and GFLOPS.
  Quantiles use linear interpolation between sorted samples. This measures
  repeated operations on reused resident inputs, not cold-cache performance.
- `GFLOPS = (2*M*N*K)/(median_ms*10^6)`, using double arithmetic to avoid
  integer-product overflow. `relative_to_cublas = cublas_median_ms/kernel_median_ms`;
  values below 1 mean slower than cuBLAS.
- Verify before and after timing. Use a full CPU reference up to 256^3 scalar
  products. Above that threshold, independently compute 128 deterministic CPU
  output entries including corners. CSV `reference_scope` and `reference_elements`
  distinguish full and sampled checks. In sampled rows, both absolute and
  Frobenius errors describe only those 128 entries; they are not full-matrix
  CPU-reference metrics.
- Additionally compare all naive and cuBLAS output entries, reject non-finites,
  and record full-matrix `gpu_cross_*` metrics. Since |A|,|B|<=1 here, use an
  absolute cross-check bound `8*gamma_K*K + 1e-7` and the same norm-error cap.
  Independent CPU samples check both implementations; cuBLAS is not treated as
  an infallible oracle. Any failed check produces a nonzero exit status.

The timer measures device event intervals, not end-to-end application latency.
For tiny matrices, host submission gaps and event/launch overhead can affect the
interval. Five warm-ups do not establish thermal steady state; GPU frequency,
desktop load, cache reuse, and the fixed implementation order can affect results.
No clocks were locked and no frequency/thermal cause is inferred from timings.

## Actual validation commands and results

Run from the repository root with GPU access (outside the restricted development
sandbox on this machine):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build --parallel
./build/gemm_test
ctest --test-dir build --output-on-failure \
  --output-log results/gemm/phase1_ctest.log
/usr/local/cuda-13.0/bin/compute-sanitizer \
  --tool memcheck --leak-check full --error-exitcode 1 \
  --log-file results/gemm/phase1_memcheck.log ./build/gemm_test
./build/gemm_benchmark --warmup 5 --iterations 20 \
  --csv results/gemm/phase1_baseline.csv

# Additional CLI functionality check, not part of the baseline dataset:
./build/gemm_benchmark --m 2 --n 3 --k 4 --warmup 0 --iterations 2 \
  --csv build/gemm_cli_check.csv
```

Use `mkdir -p results/gemm` first if reproducing in a checkout without that
directory. The CSV command overwrites the selected file; choose another path to
preserve the recorded dataset.

Release build succeeded. Final CTest: **2/2 passed**, including the preserved
Phase 0 smoke test (0.41 s) and GEMM test (0.45 s). These are harness wall times,
not kernel benchmarks. The GEMM test passed all 13 cases / 26 comparisons.
Largest full-reference test absolute errors were 1.335144e-5 (naive) and
4.768372e-6 (cuBLAS), both at 256 cubed. The largest full-reference relative
Frobenius errors were 2.901761e-7 and 1.512288e-7 respectively.

Final memcheck exited 0:

```text
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
```

Logs: [CTest](../results/gemm/phase1_ctest.log) and
[Compute Sanitizer](../results/gemm/phase1_memcheck.log).
The initial in-sandbox GEMM attempt passed host checks but failed to create a
CUDA stream because no CUDA device was visible; GPU checks then ran successfully
outside the sandbox. CLI tests also confirmed rejection of zero dimensions,
incomplete dimensions, and fewer than two timed iterations.

## Actual experimental results

The canonical saved run is [phase1_baseline.csv](../results/gemm/phase1_baseline.csv).
It contains 12 rows; all CPU-reference checks and full GPU cross-checks passed.
The tables below summarize that final run, not earlier exploratory executions.

| M x N x K | Naive median ms (IQR) | cuBLAS median ms (IQR) | Naive GFLOPS | cuBLAS GFLOPS | Naive / cuBLAS performance |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 x 256 x 256 | 0.022832 (0.000272) | 0.013808 (0.002080) | 1469.62 | 2430.07 | 60.48% |
| 512 x 512 x 512 | 0.145088 (0.000888) | 0.030688 (0.000928) | 1850.16 | 8747.24 | 21.15% |
| 1024 x 1024 x 1024 | 1.175920 (0.194808) | 0.158144 (0.002144) | 1826.22 | 13579.29 | 13.45% |
| 2048 x 2048 x 2048 | 11.973600 (0.625192) | 1.250896 (0.038120) | 1434.81 | 13734.05 | 10.45% |
| 4096 x 4096 x 4096 | 142.069748 (13.224770) | 13.738064 (0.716384) | 967.40 | 10004.24 | 9.67% |
| 257 x 509 x 131 | 0.022608 (0.001888) | 0.010752 (0.001264) | 1515.97 | 3187.59 | 47.56% |

| M x N x K | CPU scope | Naive max abs / relative norm error | cuBLAS max abs / relative norm error | Status |
| --- | --- | ---: | ---: | --- |
| 256 x 256 x 256 | Full matrix | 1.335144e-05 / 2.901761e-07 | 4.768372e-06 / 1.512288e-07 | PASS |
| 512 x 512 x 512 | 128 sampled entries | 1.144409e-05 / 3.782322e-07 | 5.722046e-06 / 2.162852e-07 | PASS |
| 1024 x 1024 x 1024 | 128 sampled entries | 1.907349e-05 / 5.025508e-07 | 7.629395e-06 / 2.521327e-07 | PASS |
| 2048 x 2048 x 2048 | 128 sampled entries | 5.340576e-05 / 8.327163e-07 | 1.867115e-05 / 4.768798e-07 | PASS |
| 4096 x 4096 x 4096 | 128 sampled entries | 1.373291e-04 / 1.273511e-06 | 1.373291e-04 / 1.273511e-06 | PASS |
| 257 x 509 x 131 | 128 sampled entries | 2.861023e-06 / 2.191452e-07 | 2.861023e-06 / 2.191452e-07 | PASS |

The CPU reference is complete only for the 256-cubed benchmark. All other rows
use 128 CPU entries. In the recorded 4096-cubed and rectangular cases the two
full GPU outputs matched exactly; this is an observation for these inputs and
library version, not a guarantee of identical summation orders in general.

cuBLAS is faster in all six saved cases. The naive path has no explicit data
reuse across threads and executes a serial K loop per output; cuBLAS can select
more efficient implementations. The relative gap grows with size in this run.
These timings alone do not identify a cache, occupancy, bandwidth, or compute
bottleneck. The slower GFLOPS at 4096 and the nonzero IQR are recorded without
attributing them to a specific unmeasured mechanism.

## Environment and telemetry

RTX 5070 Ti Laptop GPU, compute capability 12.0; driver 580.126.09;
CUDA runtime/driver API 13000; cuBLAS raw version 130101; NVCC 13.0.88;
GNU C++ 11.4.0; Release; architecture 120. Each CSV row records these build/API
fields and the seed. [phase1_environment.txt](../results/gemm/phase1_environment.txt)
records OS and tool commands. Historical hardware details are in
[environment.md](environment.md).

Read-only NVIDIA-SMI snapshots were saved before, during, and after the final
run with this query (change the filename for each snapshot):

```bash
nvidia-smi \
  --query-gpu=timestamp,name,driver_version,pstate,temperature.gpu,power.draw,power.limit,clocks.current.graphics,clocks.current.memory \
  --format=csv --filename=results/gemm/phase1_gpu_before.csv
```

| Snapshot | P-state | Temperature C | Power W | Graphics MHz | Memory MHz |
| --- | --- | ---: | ---: | ---: | ---: |
| [Before](../results/gemm/phase1_gpu_before.csv) | P8 | 55 | 16.91 W | 772 MHz | 405 MHz |
| [During](../results/gemm/phase1_gpu_during.csv) | P0 | 62 | 51.37 W | 2295 MHz | 14001 MHz |
| [After](../results/gemm/phase1_gpu_after.csv) | P8 | 55 | 17.04 W | 847 MHz | 405 MHz |

Power limit was reported as N/A. These three snapshots are not continuous
monitoring or per-kernel power measurements. Timestamps are preserved exactly as
emitted by NVIDIA-SMI. No throttling diagnosis is established. AC/battery mode,
fan policy, ambient temperature, and competing desktop activity were not
controlled. Laptop power and clock variability limit cross-run comparisons.

## Remaining limitations and implementation decisions

- Only FP32, contiguous, non-overlapping, unbatched matrices with alpha=1 and
  beta=0 are supported. No strides, transposition API, or mixed precision yet.
- Arithmetic-size validation cannot ensure sufficient physical memory. The
  naive grid and cuBLAS int-interface limits are explicitly checked. Validation
  rejects K*u>=1 because its forward-error model is then unusable.
- Large benchmark CPU verification is sampling, not an exhaustive proof.
  Full GPU comparison can miss common-mode errors, and the independent samples
  can miss unsampled entries. All automated correctness cases use full CPU
  references; the reported scope is explicit in every benchmark row.
- The theoretical entry bounds are conservative. The separate 1e-4 norm cap
  was added during review before the final recorded run to prevent overly
  permissive large-K norm checks. No bounds were relaxed to make a result pass.
- Checked explicit cleanup is used on normal paths; exception-path destructors
  log cleanup errors without replacing the original failure.
- Implementation choices include the size-validated public shape, separate scalar
  oracle and asynchronous launchers, cuBLAS operand swap and pedantic precision,
  persistent resources, non-default stream tests, deterministic sampling,
  event timing with IQR, and explicit environment/verification-scope fields.
- No shared-memory/register tiling, Tensor Core optimization, profiling claims,
  system configuration changes, commit, or push is part of Phase 1.

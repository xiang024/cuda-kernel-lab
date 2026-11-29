# Phase 2: progressive FP32 GEMM optimization

> Historical optimization experiments below used validation v1. Read the [independent audit](phase2_performance_audit.md) and [validation v2 finalization](validation_v2.md) before interpreting performance or correctness claims. Stable 80% cuBLAS performance is not established.

This phase implements eight optimization stages and a small configuration sweep
for the RTX 5070 Ti Laptop GPU (sm_120). It preserves the Phase 1 naive kernel,
CPU oracle, cuBLAS wrapper, numerical tolerances, and recorded Phase 1 results.
All code and experiments use FP32 inputs/outputs and ordinary FP32 FMA; no TF32,
Tensor Cores, Reduction, Softmax, or Attention is implemented.

## Interface and mathematical contract

The contract remains `C[M,N] = A[M,K] * B[K,N]`, row-major contiguous storage,
positive dimensions, alpha=1, beta=0. Indexing is `A[row*K+p]`, `B[p*N+col]`,
`C[row*N+col]`. Shape and byte-count validation is reused from Phase 1.
The caller owns correctly sized non-overlapping allocations and the stream.

`include/gemm_kernels.hpp` exposes a registry of independently selectable
launchers and their block/tile metadata. All launchers are asynchronous, accept
a caller-supplied stream, check launch errors, and reject unsupported grid sizes
before narrowing. Callers synchronize and check execution errors. All shared
memory barriers are block-uniform; output bounds checks never skip a barrier.

## Preserved variants and controlled experiments

| Stage | Names | Configuration and purpose |
| --- | --- | --- |
| Phase 1 | `naive` | Original 16x16 one-output-per-thread baseline, unchanged |
| 1: access | `strided`, `coalesced` | Identical 8x32 output tiles, 256 threads; change only thread/output mapping |
| 2: shared | `shared16`, `shared32` | 16x16 or 32x32 block/tile, cooperative loads and two block barriers per K tile |
| 3: 1D registers | `reg1d32`, `reg1d64` | BM=64, BN=32/64, BK=8, eight output rows/thread, 256/512 threads |
| 4: 2D registers | `reg2d64`, `reg2d128` | 64x64x16 with 8x4 outputs/thread; 128x128x16 with 8x8 outputs/thread |
| 5: vector loads | `vector64`, `vector128` | Same register tiles, global float4 loads and aligned row-major shared stores |
| 6: shared layout | `bank64`, `bank128` | Same tiles, transpose shared A into [BK][BM+1] with padding |
| 7: warp tiles | `warp64`, `warp128` | Block 64x128 / 128x128, warp 32x32 / 64x32, 256 threads |
| 8: software prefetch | `double128` | warp128 mapping, two shared tile buffers, prefetch next tile into registers |
| configuration sweep | `bank128_k8`, `bank128_k32`, `bank64x128` | BK=8/32 at 128x128; or 64x128x16 with 4x8 outputs/thread |
| library | `cublas` | Unchanged persistent FP32 pedantic handle, no TF32 |

Only one optimization stage was implemented at a time. Each stage passed the
full CPU-reference suite before the next was added; `validation/stage01.log`
through `stage09.log` retain that progression. There is no automatic best-kernel
dispatcher: selection is explicit, and slower experiments remain selectable.

### Coalescing

In the coalesced control, a warp's lanes cover consecutive columns of one row;
in the strided control, consecutive lanes cover different rows first. Both use
the same output tile, thread count, arithmetic, and guards. This isolates mapping
better than changing the block shape at the same time. The original naive
16x16 baseline is also remeasured. Coalescing alone need not beat that baseline.

### Shared and register reuse

Shared tiling loads an A and B submatrix cooperatively, zero-fills out-of-range
elements, synchronizes, and reuses the tile for many outputs. A second barrier
prevents overwriting data while another warp still reads the previous tile.

One-dimensional register tiling reuses one B value across eight accumulated rows
per thread. Two-dimensional tiling accumulates an outer product of A and B
register fragments into 8x4 or 8x8 FP32 accumulators. K tiles are traversed in
increasing order with explicit `fmaf`; extra padded iterations multiply zeros.
Larger output tiles increase reuse but also increase register/storage demand.

### Vectorization and safe fallback

float4 loads are dispatched only when A and B are 16-byte aligned and K and N
are multiples of four. Loads still check row and K/N tile boundaries and
zero-fill invalid vector chunks. No float4 operation crosses a partial row.
C stores remain scalar, so C alignment is not a vectorization precondition.

For misaligned pointers or non-aligned strides, vector/bank variants instantiate
the same tiling/mapping with scalar loads; warp variants use a scalar warp path.
`double128` falls back to the non-prefetched scalar warp128 path. The CSV records
`float4`, `scalar`, `scalar_fallback`, or `library` explicitly. Thus a ragged
case's label does not falsely imply that float4 instructions were executed.

### Bank layout

In the row-major shared A layout, multiple rows requested by a warp can map to
the same bank. Transposing A makes the output-row coordinate contiguous;
padding BM to BM+1 also changes the bank mapping of cooperative stores. B uses
contiguous column fragments with broadcasts between row groups. This is a
layout optimization experiment, not proof that every load/store is conflict-free.
Its actual bank-conflict counters were unavailable due to profiling permissions.
The model follows NVIDIA's
[global coalescing and shared bank guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/).

### Warp tiling and double buffering

Each warp owns an explicit WM x WN output region. Lanes form a 4x8 logical grid;
each lane accumulates `(WM/4) x (WN/8)` outputs. This changes fragment reuse and
warp-local access compared with the block-wide register layout.

Double buffering was feasible within default shared-memory limits and tested as
a latency-hiding hypothesis. It loads the next A/B tile into float4 registers
before current-tile FMAs, then writes to the alternate shared buffer and executes
a block barrier. The two buffers prevent a writer from overwriting another
warp's current data. This uses software prefetch, not cp.async or TMA, and does
not establish actual load/compute overlap without instruction/stall evidence.
It increases storage demand and is retained even where it is not the winner.

## Correctness and sanitizers

The original two CTest tests remain. `gemm_optimized_correctness` exercises every
registered CUDA implementation against the full FP64 CPU reference on 21 cases:
the required small/rectangular/square cases, additional tile-boundary cases,
zero/negative/identity inputs, two misaligned-pointer cases, and both default
and non-default streams. Buffers are poisoned and adjacent output guards checked.
Final coverage is 19 CUDA implementations x 21 cases = 399 comparisons.

Phase 1 tolerances are unchanged. The validator uses the per-entry forward bound
and a separate relative Frobenius cap of 1e-4, rejects non-finites, and checks
exact zero norm when the reference is zero. No tolerance was relaxed. See
[gemm_baseline.md](gemm_baseline.md) for the derivation and reference precision.

Final checks passed: CTest 3/3; memcheck 0 errors and 0 bytes leaked;
racecheck 0 errors/0 warnings/0 hazards; synccheck 0 errors. Full logs are in
[results/gemm/phase2/validation](../results/gemm/phase2/validation/).

## Reproducible workflow

From the repository root, on a GPU-accessible terminal:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build --parallel
./build/gemm_benchmark --list-kernels
python3 scripts/validate_phase2.py --sanitizers

# A new directory is required; saved sessions are never silently overwritten.
python3 scripts/run_phase2.py --output results/gemm/phase2/my_session
python3 scripts/analyze_phase2.py --session results/gemm/phase2/my_session

# An individual variant plus freshly measured naive/cuBLAS baselines:
./build/gemm_benchmark --kernels bank128 --m 2048 --n 2048 --k 2048 \
  --warmup 10 --iterations 30 --csv build/custom_bank128.csv

# Only after benchmarking; this may return exit 2 for unavailable counters.
python3 scripts/profile_phase2.py
```

The benchmark itself requires only the CUDA/C++ toolchain. Analysis uses the
already available Python matplotlib/NumPy packages. Scripts install nothing.
Project GPU scripts share a Linux advisory lock. This prevents these scripts
from overlapping with each other; it cannot exclude unrelated desktop/GPU work.

## Measurement policy and artifacts

- Final canonical session: `results/gemm/phase2/session_final/`.
- Eight shapes: square 256,512,1024,2048,4096; (257,509,131), (512,1024,256),
  and (1000,769,513), where tuples are (M,N,K).
- Ten warm-ups and thirty individual event timings per implementation/shape.
  All nineteen CUDA versions and cuBLAS use the same inputs and stream.
  Kernel order is deterministically shuffled, with the same policy per shape.
- Allocation, transfer, CPU reference, handle/event construction, and validation
  are outside event intervals. An untimed cuBLAS output is validated first;
  every kernel is checked before and after timing against independent CPU values
  and the complete cuBLAS output. cuBLAS is also actually timed in the session.
- CPU reference is full up to 256^3 products and otherwise samples 128 entries.
  CPU Frobenius/absolute errors for sampled rows are only sample metrics, not
  exhaustive CPU verification of a large matrix.
- Save median, Q25/Q75, IQR, min/max, all 30 raw samples, GFLOPS, TFLOPS,
  naive speedup, cuBLAS percentage, error/tolerance, path and tile metadata.
- `environment.json` stores command lines, source hashes, versions and checksums
  proving that the original Phase 1 result files remained unchanged.
- `telemetry.csv` samples NVIDIA-SMI approximately every 0.5 seconds. The interval
  also includes CPU validation and host gaps, so idle observations are expected.
- Separate stage CSVs include the stage's variants plus the exact same-session
  naive/cuBLAS rows. They are derived views, not separate measurements.
- `session/` preserves the first 136-row exploratory session. `session_tuned/`
  is explicitly marked INVALID because it overlapped sanitizer execution; none
  of its timings are used for claims or charts. That scheduling error motivated
  the advisory lock and completed-session guard in the analysis script.

GFLOPS = `2*M*N*K / (median_ms*1e6)`; TFLOPS = GFLOPS/1000;
speedup = naive_ms/kernel_ms; cuBLAS percentage = 100*cublas_ms/kernel_ms.
IQR is a spread statistic, not a confidence interval. Comparisons use repeated
resident inputs (warm cache), not end-to-end latency or cold-cache throughput.

## Results and evidence limits

See [complete comparisons](gemm_optimization_results.md) for every final row,
including errors and fallback paths. The canonical CSV and charts are linked
from the README. Results are selected from the measured suite, not a held-out
autotuning dataset, and no claim extends to untested sizes or devices.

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

The 4096-cubed winner `bank128_k32` reached 8.485 TFLOPS at 16.197296 ms
(IQR 1.123072 ms), 9.03x naive and 81.92% of same-session cuBLAS FP32 pedantic.
The largest observed custom throughput was 10.626 TFLOPS at 1024 cubed
(`vector64`). The highest cuBLAS percentage was 110.44% for (512,1024,256),
not a claim of general library superiority. All 160 result rows passed.

The final telemetry log contains 104 snapshots: temperature 61-71 C, power
22.31-71.51 W, graphics clocks 1132-1800 MHz, memory clocks 405-14001 MHz.
Power limit was N/A. These are whole-session observations, including idle/CPU
intervals, not per-kernel power attribution. No thermal-throttling diagnosis is
established. The first exploratory session's 2048-cubed cuBLAS percentage differed
substantially; laptop/session variability prevents interpreting one percentage
as a universal hardware limit.

At 4096 cubed, the strided control took 281.627 ms versus coalesced 157.547 ms,
but coalesced remained slower than original naive (146.306 ms). Shared32 improved
over shared16 at this size, while neither approached the register-tiled variants.
Transposed/padded bank128 (18.134 ms) did not improve over vector128 (18.066 ms)
in this final run; bank-layout edits alone are not guaranteed performance gains.
Warp128 (23.177 ms) regressed relative to bank128, and double128 (19.654 ms,
IQR 6.504 ms) improved its median but remained behind the best register tile.
BK=32 won at 4096, while BK=8 and the 64x128 output tile did not. These slower
experiments are preserved rather than presenting the roadmap as monotonically
improving. No counter-backed explanation for these regressions is available.


### Profiling access and compiler resources

Nsight Compute was attempted with sections for global/shared memory, occupancy,
register/resource limits, cache behavior, scheduling, and warp stalls. It failed
with `ERR_NVGPUCTRPERM`. The final script explicitly uses `--clock-control none`.
No profiling permissions or system settings were modified. See
[profiling/status.json](../results/gemm/phase2/profiling/status.json) and
[profiling/naive.log](../results/gemm/phase2/profiling/naive.log).
According to the official
[Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/),
that error means the user lacks performance-counter access. No bank-conflict
rate, achieved occupancy, cache hit rate, or warp-stall measurement is claimed.
Timing output in profiling target logs is instrumented and is excluded from
performance comparisons.

`compiler_resources.txt` is actual `cuobjdump --dump-resource-usage` output from
the final executable; these are static resource counts, not profiler counters.
Examples for aligned vector paths: bank128 uses 108 registers/thread and
17,472 tool-reported shared bytes; warp128 uses 94 and 17,472; double128 uses
115 and 33,920; bank128_k32 uses 128 and 33,920. All listed kernels have zero
reported local and stack bytes. Shared byte totals include compiler/runtime
accounting and can exceed the source arrays. These observations show resource
cost, but do not prove a specific measured bottleneck or achieved occupancy.

## Retained regressions and limitations

More advanced does not mean faster. Use the final tables to compare matched
configurations: strided/coalesced, shared16/shared32, scalar/vector loads,
vector/bank layout, warp tiles, and single/double buffering. The extra BK and
output tile configurations test resource/reuse tradeoffs. All slower versions
remain independently selectable; the README highlights measured winners only.

No automatic dispatch, strided/batched GEMM, general alpha/beta, mixed precision,
async copy engine, multi-GPU, or Tensor Core path is provided. Physical memory
availability and device-specific grid limits still constrain valid allocations.
The laptop's power/frequency and unrelated desktop activity are uncontrolled.
Do not infer throttling, cache, bandwidth, or stall causes without counters.
Small event intervals can include host submission gaps. Longer warm-ups and
multiple independent sessions would be needed for robust cross-session claims.

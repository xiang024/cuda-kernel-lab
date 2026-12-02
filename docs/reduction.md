# FP32 parallel reduction: design and usage

Four custom CUDA sum kernels and a CUB FP32 library baseline implement
`output[0] = sum(input[0:n])`. All are independently selectable. Numerical
code remains split by responsibility; no kernel, CPU reference, CMake target
or correctness test was changed during documentation/runner consolidation.
See [results and cohorts](reduction_results.md) and
[validation evidence and reproduction](reduction_validation.md).

The numerical implementation passed the archived 677-case suite, five CTests
and 20 sanitizer runs. The user separately exercised the consolidated entry
point's two-variant and default five-variant modes, with 2100 timed outputs
passing both recorded criteria. See [entry-point acceptance](reduction_validation.md#consolidated-runner-acceptance).
These are separate records from the original numerical validation archive.

## Layout and API contracts

| Implementation | Source | Operation scope |
| --- | --- | --- |
| `atomic_block` | `src/reduction_baseline.cu` | Reset + one-block atomic reduction |
| `shared_tree` | `src/reduction_shared.cu` | One-block shared tree and direct store |
| `warp_shuffle` | `src/reduction_warp.cu` | One-block register shuffles and direct store |
| `two_stage` | `src/reduction_two_stage.cu` | Multi-block partials + one final kernel |
| `cub` | `src/reduction_cub.cu` | `cub::DeviceReduce::Sum`, library-selected geometry |

Public APIs are in `include/reduction.hpp` and `include/reduction_cub.hpp`;
`src/reduction_cpu.cpp` contains the independent FP64 reference, geometry query
and comparison criteria. `tests/reduction_test.cpp` and
`benchmarks/reduction_benchmark.cpp` remain separate. Use C++17/CUDA C++17.

Device pointers must be valid, float-aligned and non-overlapping. Empty input
may be null and overwrites output with zero. Operations enqueue work on the
supplied stream; callers keep buffers alive and synchronize to observe results
and asynchronous errors. CUDA calls and immediate launch errors are checked.
Workspace belongs to the caller, is allocated before timing and must not be
shared between concurrent operations. No tolerance or arithmetic mode changed.

## Atomic baseline

`cuda_lab::reduction::sum_baseline` computes one scalar
`output[0] = sum(input[i], i=0..count-1)` using FP32 arithmetic.
It launches exactly one block (256 threads by default). Thread `t` accumulates
indices `t, t + blockDim.x, ...` while the index is below `count`. Adjacent
threads access adjacent floats. Every active thread atomically adds its partial
sum to the output, which the launcher first clears on the same stream. There is
no shared memory, barrier, shuffle or second kernel stage in this version.

This intentionally simple baseline uses only one SM, has long serial partial
sums for large inputs and contended atomic updates. It is not a GPU-wide
optimized reduction. Atomic update ordering can vary, so fixed inputs and seeds
do not guarantee bitwise reproducibility. Numerical agreement and bitwise
equality to a once-rounded FP64 reference are reported separately.

The asynchronous API checks arguments, hardware block limits, CUDA calls and
launch errors. It requires valid device allocations, float alignment,
non-overlapping input/output, and finite inputs for the reference model.
The caller synchronizes the supplied stream to observe completion/runtime
errors and before freeing memory. A null input is permitted only for an empty
array, whose sum is zero. No allocations or transfers occur in the launcher;
the required output reset is part of the operation.

## Shared-memory tree

1. Thread `t` accumulates `input[t + j*blockDim.x]` in a private FP32 register
   while its index is below `count`. Thus every element contributes exactly once,
   including non-divisible tails. Threads without inputs contribute zero.
2. Each thread writes its partial sum to `partials[t]`, followed by a block-wide
   barrier. Dynamic shared memory uses `threads_per_block*sizeof(float)` bytes
   (at most 4096 bytes for the supported 1..1024 thread range).
3. Set `active=blockDim.x`. While `active>1`, set `next=ceil(active/2)`.
   Threads `t < active-next` add `partials[t+next]` to `partials[t]`.
   All threads synchronize; the next active prefix has length `next`.
4. Thread zero writes `partials[0]` directly to the output, replacing any old
   value without a separate reset. The empty-array path uses a memset instead.

For `active=5`, the first round combines `(0,3)` and `(1,4)`, retaining slot 2;
the next round combines `(0,2)`, and the final round combines `(0,1)`. No value
is dropped. Destinations and source ranges are disjoint within each round.
Every thread executes every barrier, including threads whose input is empty
and threads outside the current active prefix. There is no implicit warp-sync
assumption, early return inside the kernel, shuffle, global atomic or second
reduction stage.

Both implementations still use only one block. The shared tree removes atomic
contention and changes the merge order; it does not distribute large inputs
across SMs. It is slightly slower at some measured sizes. No bank-conflict,
occupancy or memory-traffic improvement has been measured or claimed.

## Warp shuffle

1. Each thread accumulates the same strided input subsequence as the older
   variants. Threads without inputs contribute zero and continue participating.
2. Each physical warp reduces its registers with indexed `__shfl_sync` at
   offsets 16, 8, 4, 2 and 1. Its participation mask is the exact contiguous
   prefix of physically present lanes. For a full warp the mask is all ones;
   the code avoids a 32-bit shift by 32 when forming it.
3. If a partner lane is outside the valid value prefix, the shuffle reads the
   caller's own lane and that value is not added. Thus even unused retrieved
   values come from participating lanes. All named threads execute every
   shuffle with the same mask. `__shfl_sync` is used instead of an unconditional
   `__shfl_down_sync` to clamp invalid partners explicitly.
4. Each warp leader writes one partial sum to shared memory. A single uniform
   `__syncthreads()` publishes all those stores. The array reserves 32 floats
   (128 bytes) for up to 32 warps; only `ceil(T/32)` slots are written/read.
5. Warp zero loads those valid shared partials, zero-fills other lane registers,
   reduces the valid prefix with the same helper and writes the scalar output.
   Its physical participation mask still includes every present lane in warp
   zero, while its valid-value count is only `ceil(T/32)`.

For `T<32`, the sole warp has only `T` physical participants and one leader
sum; the final stage has one valid value. For `T=33`, the second warp contains
one physical lane. Its mask contains only lane zero, while the final stage in
warp zero combines two leader sums. Zero-input lanes remain participants;
mask construction depends on block geometry rather than input length or a
transient `__activemask()` after divergent input loops.

The uniform block barrier orders shared-memory stores/loads; shuffle operations
alone do not establish shared-memory ordering. These participation and memory
rules follow the [CUDA 13.0 shuffle documentation](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-programming-guide/index.html#warp-shuffle-functions).
The helper uses 32-lane CUDA warps for the project's sm_120 target.

At 256 threads the source has one block barrier instead of the shared tree's
nine. This is a source-level count, not a measured stall reduction or speedup.
Long per-thread input loops and the single-block limit are unchanged. No
register-pressure, occupancy, cache, bank-conflict or warp-stall metrics have
been measured for this variant.

## Multi-block two-stage

The selectable name is `two_stage`. Public entry points are:

- `two_stage_blocks(n,T)`: pure host workspace/geometry query.
- `sum_two_stage(input,output,n,workspace,workspace_count,T,stream)`.
- `compare_two_stage(result,reference,T)`.

For `n>0` and `1<=T<=1024`, the first grid has
`B=min(ceil(n/(8*T)),4096)` blocks. Stage two always has one block with the same
thread count. This deterministic eight-items-per-thread target and grid cap
are untuned initial choices, not an optimal policy for this GPU. The grid cap
keeps workspace at most 4096 floats (16 KiB) and limits second-stage work.

The caller supplies at least `B` device floats of workspace. The used workspace,
input and output must be pairwise disjoint and float-aligned. The launcher
checks byte-count representability, pointers, alignment, capacity, overlap and
the device thread limit. There is no allocation, host synchronization or
workspace/output clearing in a nonempty call. Keep all buffers alive until
stream completion, and use distinct workspace for concurrent calls on different
streams. Sequential calls on one stream may reuse the same workspace.

For `n=0`, `B=0`, input/workspace may be null and output is overwritten with
zero using a same-stream memset. For every nonempty input, including a one-block
first grid, exactly two kernels execute. No small-input fallback is hidden in
this variant; extra launch cost may make it slower for small arrays.

The same internal kernel is launched twice:

1. First-stage thread `(block,thread)` starts at `block*T+thread`, advances by
   `B*T`, and accumulates its valid inputs in FP32. Every input index has exactly
   one residue modulo `B*T`, so it belongs to exactly one thread. Adjacent lanes
   access adjacent inputs. Non-divisible tails need no padding or out-of-range
   loads. Threads without inputs contribute zero and still participate.
2. Each block uses the previous stage's shuffle algorithm: an exact physical
   participation mask, clamped indexed-shuffle partners, one scalar per warp
   in shared memory, one uniform block barrier, and a final shuffle in warp zero.
   Lane zero writes `workspace[blockIdx.x]`; no blocks write the same scalar.
3. A one-block second launch reads all `B` partials with a thread-strided loop,
   applies the same block reduction and directly overwrites `output[0]`.

Both launches use the caller's stream. Stream ordering makes all first-stage
stores visible before stage two starts; no inter-block barrier, global atomic,
host wait or cross-stream event is required. Each launch has an immediate error
check; the caller must synchronize to catch asynchronous execution errors.

The shuffle helper is kept local to the new translation unit so the historical
warp source remains byte-for-byte unchanged. The new block reduction follows
the same participation and shared-memory ordering rules described in
[the warp-shuffle design](reduction.md#warp-shuffle). The helper reserves 128 bytes of
shared memory per block and supports partial warps. First-stage blocks can run
on multiple SMs; actual utilization, bandwidth and performance remain unmeasured.

## CUB FP32 library baseline

Local header inspection found CUDA 13.0's CUB under
`/usr/local/cuda-13.0/include/cccl/`, with `CUB_VERSION=300001` (3.0.1).
CMake locates `cub/device/device_reduce.cuh` in the selected toolkit and prints
the header root; override `CUDA_LAB_CUB_INCLUDE_DIR` if needed. No package is
installed. This is a header-only CUDA dependency, not a separately linked CUB
runtime library.

The selectable name `cub` invokes `cub::DeviceReduce::Sum` with `const float*`
input, `float*` output and a zero FP32 initial value. The wrapper asserts that
the accumulator deduction used by the installed dispatch is `float`, using
`cuda::std::__accumulator_t<cuda::std::plus<>,float,float>`. It does not use a
double accumulator, mixed precision, TF32 or a reproducible superaccumulator.
All instantiated kernels inherit the target's `--ftz=false` compilation flag.

The count argument is `int` up to `INT_MAX`, otherwise signed 64-bit, avoiding
silent truncation while retaining the conventional 32-bit-count path for the
default sizes. Actual compiled CUB version and precision are printed in the
benchmark log; version/header hashes and CMake configuration are retained.
Header hashes describe the session-time source snapshot; the compiled version
printed by the executable is authoritative for that binary.
The accumulator assertion uses an implementation-detail alias present in this
installed CCCL revision. A future header change may require source review; a
compile failure is preferable to silently changing the precision baseline.

`CubSumPlan` fixes input/output/count/stream/device. Construction checks pointer
alignment/non-overlap and calls the documented null-storage query once, without
launching a reduction. `workspace_bytes()` returns the required byte capacity.
The caller allocates temporary storage before timing. A nonempty `run` requires
256-byte-aligned, non-overlapping storage of at least that capacity and checks
that the current device matches the query device. It calls CUB once, with
checked CUDA return/launch status, without allocating or issuing another
explicit storage-query call.

The caller owns the buffers, keeps them alive through stream completion and
uses separate workspace for concurrent calls. Plans and storage can be reused
for sequential calls on their fixed stream. The workspace is opaque bytes:
unused padding need not be initialized or interpretable as partial FP32 sums.
Empty input is handled by the wrapper with an output-zero memset and no CUB
kernel/workspace; this verifies API semantics, not CUB's internal empty path.

CUB chooses its block count, block size, algorithm and dispatch policy. CSV
`threads` is `auto`, and `first_stage_blocks` is empty for CUB, not an invented
geometry. `--threads` controls custom kernels and the comparison accuracy
target only. `workspace_bytes` is the actual queried capacity.

## Numerical validation

### FP64 reference and atomic forward bound

`reference_fp64` sequentially accumulates both the sum and sum of absolute input
values in FP64. Inputs are converted exactly from FP32. NaN/Inf inputs are
rejected. `compare_baseline` rejects nonfinite outputs and uses a forward-error
bound, not a fixed relative epsilon. Cancellation can make relative error large
even when the absolute error is small.

For `n` inputs and `T` threads, let `p=min(n,T)`,
`d=ceil(n/T)+p`, `u32=2^-24`, `u64=2^-53`, and
`gamma(q,u)=q*u/(1-q*u)`. The largest path from an input to the final result
has at most `d` additions. Let `g32=gamma(d,u32)`, `g64=gamma(n,u64)`,
and `S=reference.absolute_sum/(1-g64)`. This bounds the exact absolute sum
including the FP64 absolute-sum reference rounding. A conservative absolute
comparison bound is

```text
(g32 + g64) * S
  + (n * FP32_denorm_min + 4 * p * FP32_min_normal) / (1 - d*u32).
```

The second term allows local gradual underflow plus global FP32 atomic flushes.
Global FP32 atomic addition may flush subnormal operands/results even with
`--ftz=false`; see the [NVIDIA PTX atom instruction documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom).
Four minimum-normal units per atomic conservatively cover two flushed operands,
a flushed result and rounding. Local additions explicitly compile with FTZ
disabled. The comparison bound is rounded outward on conversion to double.

The model refuses `d*u32 >= 1`, `n*u64 >= 0.5`, and `S > FP32_max/2` rather
than certifying an unusable bound or possible intermediate overflow. Other
checks require `(1+g32)*S + underflow <= FP32_max` to exclude intermediate
overflow, where `underflow` is the second term above. Other
finite-input cases can execute but are outside this validator's certified
domain. Near those limits the bound is conservative and may not detect small
missing contributions: memory guards, sentinels, analytically known cases and
stale-output checks complement numerical comparison. A scalar tolerance cannot
prove every input was read. No empirical tolerance tuning has been performed.

### Shared-tree bound

The independent FP64 sum and absolute-sum reference are retained. For `n>0`,
the shared tree has maximum addition depth
`d=ceil(n/T)+ceil(log2(T))`. With the same `gamma`, `u32`, `g64` and corrected
absolute sum `S` defined in [the baseline error model](reduction.md), use

```text
g32 = gamma(d, u32)
underflow = (n + T - 1) * FP32_denorm_min / (1 - d*u32)
absolute_bound = (g32 + g64)*S + underflow
```

Local and tree additions compile with gradual underflow (`--ftz=false`). There
is no global atomic FTZ term for this variant. The `n+T-1` term conservatively
counts all local/tree additions, including additions of zero. For `n=0`, use
zero addition depth and zero underflow allowance. Existing finite/range/error-
model-domain checks and outward rounding are retained. A different addition
graph justifies a different bound; no observed result determines its size.

### Warp-shuffle bound

For `T` threads, the merge depth is bounded by

```text
ceil(log2(min(T,32))) + ceil(log2(ceil(T/32))) = ceil(log2(T)).
```

The lane-zero dependency graph contains `T-1` merge additions; other lane
registers may compute unused intermediate values. The maximum local addition
depth is still `ceil(n/T)`. Therefore the shared-tree forward-error model also
bounds this warp graph: the same depth, gradual-underflow allowance and FP64
reference correction apply. `compare_warp_shuffle` reuses that machinery
without changing either existing variant's formula. Identical bounds do not
imply identical addition order, output bits, or realized numerical errors.

### Two-stage bound

The full-input FP64 sum/absolute-sum reference is unchanged. For `n>0`:

```text
B = two_stage_blocks(n,T)
L = ceil(log2(T))
d = ceil(n/(B*T)) + ceil(B/T) + 2*L
A = n + B*T + T - 1
g32 = d*u32/(1-d*u32)
underflow = A * FP32_denorm_min / (1-d*u32)
absolute_bound = (g32 + g64)*S + underflow
```

Here `g64` and corrected absolute sum `S` are the same as in
[the baseline model](reduction.md). The longest path includes a first-stage
local loop/merge and a second-stage local loop/merge. Counting at most `n`
first-stage local additions, `B*(T-1)` block merges, `B` second-stage local
additions and `T-1` final merges gives `A`. This conservatively includes zero
additions and unused zero-contribution lanes. Stores/loads preserve FP32 bits.
There is no atomic FTZ term; local/tree additions compile with `--ftz=false`.

For empty input the addition depth and underflow allowance are zero. Existing
NaN/Inf rejection, FP64 correction, range/domain checks and outward bound
rounding are retained. The original three variants' formulas are unchanged.
No result-dependent epsilon adjustment is made. Reduction-order differences
can change the output bits; numerical agreement and bitwise equality to the
once-rounded reference remain separate fields.

### Common accuracy target and CUB

The independent full-input FP64 sum and absolute-sum reference is unchanged.
No CUB result serves as the correctness oracle. NaN/Inf, sentinels, known exact
sums, subnormal fixtures, repeat-call overwrite and guard checks remain active.

Custom variants retain their mathematical graph-specific forward bounds. The
CUB graph is architecture/version dependent, so its path depth is **not**
assumed equal to our custom grid. Instead, before any measurement, declare the
existing `compare_two_stage(reference,--threads)` bound as CUB's comparison
accuracy target. That threshold is derived from the custom two-stage graph,
not from fitting observed outputs. Both CUB and the compared two-stage kernel
must meet this same target. A CUB target failure does not by itself prove a CUB
bug; preserve it and investigate the reduction-order difference, rather than
relaxing the threshold to obtain a pass.

New CSV fields distinguish the meanings:

| Field | Meaning |
| --- | --- |
| `validation_method` | `graph_forward_bound` for custom variants; `two_stage_accuracy_target` for CUB |
| `absolute_bound` | The selected model's acceptance threshold; for CUB, a target rather than its proven forward bound |
| `accuracy_target_threads` | Custom two-stage thread count defining the additional common target for all rows |
| `common_accuracy_target_status` | Whether every timed output met that same target; additional to the original model-specific `correctness` |
| `cub_performance_pct` | `100 * median_CUB_ms / median_variant_ms`, only when both rows pass their own criteria and the common target |

Older diagnostic variants may pass their original bound but fail the additional
common target. Their original status remains recorded, their common-target
status is explicit, and their CUB percentage is blank. Such a diagnostic row
does not invalidate an otherwise complete session, but is not eligible for an
equivalent-accuracy CUB performance claim. CUB and two-stage criteria already
equal the common target. If either fails its primary criterion, the session
fails. No timed samples are dropped or filtered to compute medians.

This target remains conservative for large, highly cancelling inputs. It does
not prove every input contribution was included. Structured exact cases and
memory checks complement it. Numerical agreement is distinguished from bitwise
equality to the once-rounded FP64 reference. Same-device reproducibility is not
claimed merely because a result matches that reference once.

## Build and verification

```bash
export PATH="/usr/local/cuda-13.0/bin:$PATH"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TESTING=ON
cmake --build build --target reduction_test reduction_benchmark -j
```

Architecture 120 is the default and remains configurable. CMake locates CUB
headers in the selected toolkit (including its `cccl` subdirectory); override
`CUDA_LAB_CUB_INCLUDE_DIR` if needed. No package or driver change is required.
For full validation and named logs, follow [the validation guide](reduction_validation.md).

## Benchmarking

From the repository root, use one entry point:

```bash
# All five implementations (default).
python3 scripts/run_reduction.py

# Selected implementations, with the same timing and numerical conventions.
python3 scripts/run_reduction.py --variants atomic_block
python3 scripts/run_reduction.py --variants two_stage,cub

# Larger two-stage/CUB comparison; maximum input is about 1 GiB on host and device.
python3 scripts/run_reduction.py --variants two_stage,cub --sizes 16777215,16777216,16777217,67108863,67108864,67108865,268435455,268435456,268435457
```

The default six lengths are 256, 4096, 65536, 1000003, 4194305 and 16777216,
with seed 2026, 256 custom threads, 10 warm-ups and 50 timed samples per variant.
The runner supports `--variants`, `--sizes`, `--seed`, `--threads`, `--warmup`,
`--iterations`, `--binary` and `--output`. Warm-ups must be at least 10 and
samples at least 30. Lengths must be distinct positive integers. Empty-array
semantics are tested in the correctness suite rather than bandwidth runs.
`--threads` controls custom kernels and CUB's comparison accuracy target,
not CUB's own geometry. Use `--help` for all defaults.

New sessions use `results/reduction/benchmarks/<UTC timestamp>/` and metadata
revision `consolidated_reduction_entry_v1`. Existing output directories are
refused. The shared GPU advisory lock serializes cooperating experiment scripts.
Do not run other GPU jobs, sanitizers or profilers during timing. Keep power
and thermal conditions consistent and retain complete and failed sessions.
The runner does not build, install dependencies, or change GPU settings.

Each CUDA-event interval contains one complete overwrite-sum invocation on
the same nonblocking stream. The atomic variant includes its required reset;
shared/warp variants write directly; two-stage includes both kernels; CUB
includes the library operation's required work. Explicit storage queries,
allocations, H2D/D2H, CPU references, sentinels and verification are outside
timing. Host submission gaps and library dispatch effects can be included;
these are operation latencies, not isolated kernel-body times.

Inputs are resident and reused without cache flushing. MT19937 outputs are
scaled in FP64 then rounded to general FP32 values near [-1,1], rather than
the earlier correctness fixture's coarse 1/8192 lattice. Every variant reads
identical inputs. A full-input independent FP64 reference is computed once per
length. A precheck precedes warm-up; every timed output is verified after stop
event completion. No sample is filtered to obtain a better result. Primary
validation failures invalidate the session. Common-target diagnostic failures
retain the original criterion status but suppress CUB percentage as defined above.

For one/two variants, order alternates forward/reverse per iteration. For three
or more, starting position also rotates by `floor(iteration/2) modulo count`.
This balances positions over the order cycle but does not enumerate every
permutation for four/five variants. Actual order is stored in raw samples.

Median/Q1/Q3 use linear interpolation at `(sample_count-1)*p`; IQR is Q3-Q1.
Effective input GB/s is `4*n/(median_ms*1e6)` in decimal units. It excludes
reset/partial/workspace traffic from the numerator, includes required operation
work in the denominator, and can reflect cache reuse; it is not measured DRAM
bandwidth. Same-session speedup is atomic median / variant median; CUB percent
is `100*CUB median/variant median`. Missing baselines yield empty fields.
Ratios across sessions use the method in [the results report](reduction_results.md).

| Artifact | Contents |
| --- | --- |
| `summary.csv` | Median, quartiles, IQR, min/max, bandwidth, ratios, errors, workspace and acceptance labels |
| `samples.csv` | Every timed duration/output/error, reference, measurement order and target status |
| `environment.json` | Command, settings, UTC times, Git status, versions, source/binary/vendor hashes and completion flag |
| `benchmark.log` | Actual device/build/CUB information, results or failure output |
| `CMakeCache.txt` | Local build-configuration snapshot; omitted from Git |
| `telemetry.csv`, `telemetry_errors.log` | Approximately 0.5-second nvidia-smi samples and query diagnostics; known empty logs remain local |

Telemetry ranges are coarse session observations, not per-kernel measurements.
N/A fields remain unavailable. Telemetry may perturb tiny timings. No occupancy,
bank-conflict, cache-hit or stall metric is inferred. `session_complete=true`
requires all expected samples, primary PASS statuses and unchanged source/binary
hashes. The benchmark uses ordinary buffers; the correctness suite supplies
aligned guards and sanitizer coverage.

## Consolidation and historical commands

The old stage-specific Python entry points are replaced by `run_reduction.py`.
Historical `results/reduction/phase3_*` and validation directories are unchanged.
Archived JSON commands and source hashes remain literal historical records.
The new runner's filename, default selection and output location are packaging
changes, not a new performance measurement or a kernel optimization.

| Previous entry | Equivalent current selection |
| --- | --- |
| `run_reduction_baseline.py` | `run_reduction.py --variants atomic_block` |
| `run_reduction_shared.py` | `run_reduction.py --variants atomic_block,shared_tree` |
| `run_reduction_warp.py` | `run_reduction.py --variants atomic_block,shared_tree,warp_shuffle` |
| `run_reduction_two_stage.py` | `run_reduction.py --variants atomic_block,shared_tree,warp_shuffle,two_stage` |
| `run_reduction_cub.py` | `run_reduction.py` (all five) |

If an old command also supplied `--variants`, retain that explicit selection
instead of the table's defaults. `--output` can select a new destination but
cannot overwrite an existing directory. Do not mix differently packaged source
snapshots automatically into the archived analysis cohort.

Exact previous runner/documentation/README/AGENTS bytes and a SHA-256 manifest
are preserved in [the pre-consolidation source bundle](../results/reduction/archive/preconsolidation_sources.tar.gz).
Inspect a member without overwriting the working tree:

```bash
tar -tzf results/reduction/archive/preconsolidation_sources.tar.gz
tar -xOf results/reduction/archive/preconsolidation_sources.tar.gz scripts/run_reduction_baseline.py
```

This bundle preserves the uncommitted pre-consolidation text; it does not invent
source versions for every older experiment. Current entry-point checks and
new GPU validation must not be retroactively attributed to historical runs.
Optional float4/tuning/automatic dispatch and Phase 4 remain outside scope.

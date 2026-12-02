# Phase 3 validation archive and review gate

Status: the user executed the archive runner successfully in
`results/reduction/validation/20261202T193959_202945Z/`: 22/22 PASS,
`validation_complete=true`, 677 direct numerical cases, CTest 5/5, and 20 named
zero-error sanitizer runs. All five memchecks also report zero leaks. Source,
test and benchmark hashes were unchanged. An offline review independently
checked these records; it ran no new GPU work. See the [final review](reduction_validation.md#final-reviewed-evidence).
Original logs are retained; this does not certify every possible input.

## User-run commands

Use the existing CUDA 13.0 environment. Stop competing GPU jobs, then configure
and build the current test executable yourself:

```bash
cd /home/bian/stage/Projects/cuda-kernel-lab
export PATH="/usr/local/cuda-13.0/bin:$PATH"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TESTING=ON
cmake --build build --target reduction_test -j
python3 scripts/validate_reduction.py
```

The runner does not build/install anything or change GPU clocks, power limits,
drivers or profiling permissions. It acquires the same advisory GPU lock as
the benchmark runners and creates a new UTC timestamp directory under
`results/reduction/validation/`. Existing output directories are refused;
failed/interrupted sessions are retained. The lock only coordinates cooperating
project scripts, not unrelated GPU applications.

Optional settings are `--build-dir`, `--output`, `--sanitizer` and `--timeout`
(positive seconds per validation command, default 900). These are validation
wall-clock limits, not kernel timings. The complete sequence can take much
longer than a benchmark. Progress reports name the current check and its log.
No benchmark is executed and no performance metric is produced.

## Required checks: 22 archived command executions

| Check group | Executions | Required evidence |
| --- | ---: | --- |
| Direct correctness program | 1 | Exactly 677 numerical cases and a successful final program summary |
| Reduction-only CTest | 1 | Five expected tests registered for the intended executable/variants, then five executed passing JUnit cases |
| memcheck | 5 | Each variant's expected case count, zero tool errors, leak checking enabled |
| initcheck | 5 | Each variant's expected case count and zero tool errors |
| racecheck | 5 | Each variant's expected case count and no reported errors/warnings/displayed hazards at warning print level |
| synccheck | 5 | Each variant's expected case count and zero tool errors |

Variants `atomic_block`, `shared_tree`, `warp_shuffle` and `cub` each prepare
127 cases. `two_stage` prepares 169, including workspace/grid-boundary checks.
The direct run and CTest intentionally exercise the same cases through both
entry points; they are not independent test populations. Sanitizer runs also
reuse the existing fixtures, with additional instrumentation rather than new
random datasets. The suite includes separate contract/rejection checks beyond
the reported numerical case counts.

CTest discovery is checked before running the sequence. Exactly five named
tests must point to the selected `reduction_test` binary with the correct
`--variant` argument. A zero exit code with no registered/executed tests cannot
pass. JUnit parsing rejects failed, skipped or missing tests. The runner does
not execute unrelated GEMM tests or rewrite GEMM validation records.

Every sanitizer command explicitly records `--tool` and `--error-exitcode 1`.
Memcheck adds `--leak-check full`. Racecheck records `--print-level warn`;
zero reported warnings/errors does not assert the absence of all informational
messages or prove correctness for untested inputs. The program's exact case
count and successful exit are required in addition to the tool's explicit
zero-error summary. Recognized tool diagnostics requiring review block a PASS.
An unfamiliar output format is not accepted automatically; retain it for
review rather than treating a missing summary as zero errors.

Expected case counts are explicit in the runner. If the suite is deliberately
extended later, update those expectations after reviewing the new coverage.
Do not change them merely to accept an old/stale executable.

## Failure, interruption and integrity handling

The runner stops at the first failure. Later checks remain `NOT_RUN`; a failed
or interrupted command cannot be relabeled PASS. On timeout or interruption,
it terminates that command's own process group, including an instrumented
child, before releasing the GPU lock. Normal exits, failure reasons and full
stdout/stderr are retained. Commands use an English locale for stable parsing;
this does not change arithmetic or GPU settings.

Source files, build cache, available CUB header files and the test binary are
hashed before and after the sequence. The benchmark binary is also hashed if
present, so it can be correlated with existing performance archives without
executing it. Any change blocks `validation_complete`. These hashes detect
changes during validation; they do not prove an executable was freshly built
from the source snapshot. Run the configure/build commands above first.

Only all 22 passing checks, correct CTest coverage and unchanged artifacts
produce `validation_complete: true`. That means the declared checks completed
for this executable and input suite; it is not a proof of correctness for all
possible inputs or comprehensive sanitizer support for every CUDA feature.

## Output files

| File | Contents |
| --- | --- |
| `summary.json` | Commands, expected/observed coverage, statuses, exit codes, hashes, versions and final completion flag |
| `checks.csv` | Compact per-check status, numerical counts, wall time and log path |
| `correctness_all.log` | Full direct-program output and exit status |
| `ctest_reduction.log` | CTest command/output and exit status |
| `ctest.xml` | Five-test JUnit evidence when CTest completes |
| `ctest_discovery.json` | Actual registered test names, commands and properties |
| `<tool>_<variant>.log` | Each named sanitizer command, full output and exit status |
| `CMakeCache.txt` | Local configuration snapshot; omitted from Git, with the original build-cache hash still recorded in `summary.json` |

JSON/CSV summaries are updated within the new archive as checks progress.
`validation_complete` remains false during execution. After execution, provide
`summary.json` and any failed log for review; a single unnamed `0 errors`
excerpt is insufficient to identify completed coverage. The completed final
user-run archive is `20261202T193959_202945Z`, linked in this document's status.

## Completed Phase 3 review boundary

The final passing archive has been reviewed and the current declared validation
status reconciled in README and the technical documents. Exact archive paths
and hashes are retained in [the final report](reduction_validation.md#final-reviewed-evidence).
Keep the two CUB performance cohorts separate and retain the limited claims
in [the results report](reduction_results.md). Completion applies to this
implementation and suite, not optional tuning or every input. Commit/push and
Phase 4 still require an explicit user request.

## Final reviewed evidence

Archive: [`20261202T193959_202945Z`](../results/reduction/validation/20261202T193959_202945Z/summary.json).
It records `status=PASS`, `validation_complete=true`, 22/22 checks, and unchanged
source/test/benchmark hashes during execution. An independent offline review
checked every command log, exact numerical counts, five executed JUnit cases,
zero tool summaries, memcheck leak summaries and hashes. No tests were rerun
by that review.

| Implementation | Direct numerical cases | Rounded-reference bit matches | Four sanitizer runs |
| --- | ---: | ---: | --- |
| `atomic_block` | 127 | 107 | PASS |
| `shared_tree` | 127 | 110 | PASS |
| `warp_shuffle` | 127 | 111 | PASS |
| `two_stage` | 169 | 137 | PASS |
| `cub` | 127 | 108 | PASS |
| Total | **677** | **573** | **20/20 PASS** |

The remaining 104 direct comparisons passed their declared numerical criteria
without matching the once-rounded FP64 reference bits. Atomic bit-match counts
can differ between instrumented runs because merge ordering is not fixed.
No CUB-versus-custom bitwise identity is inferred from this table.

CTest executed all five registered reduction tests with zero failures,
disabled tests or skips. Each implementation also completed memcheck, initcheck,
racecheck and synccheck with a successful program exit and its expected count.
All five memcheck logs report zero bytes leaked in zero allocations. Racecheck
reports zero displayed hazards, errors and warnings at warning print level.
These are observed tool results, not a proof of all possible program behavior.

Configured coverage includes empty/tiny/large arrays, irregular lengths and
blocks, warp/grid boundary cases, known exact sums, general random FP32 data,
subnormals, sentinels, aligned guards, stale-output checks and invalid workspace
contracts. NaN/Inf outputs and unacceptable errors are rejected. The sanitizer
suite exercises these correctness fixtures, not every large benchmark length.
The 1-GiB performance cases separately have full-input FP64 reference checks.

Test executable SHA-256:
`0a9136f53731fdc15e60bdc7e640e5cb45e9a15f40aa9b0a5caac106096be2dd`.

Benchmark executable SHA-256:
`c86436ca6ff0621c5cbc677eb7ac320f6d53a4d57cfacd7e0ccad0c4b2af187f`.

The latter matches all four Phase 3.5 performance sessions. Recorded source
hashes still matched the working tree at final review. The earlier stage
snippets are historical; this archive covers the current implementation,
without retroactively certifying every old executable. Validation was recorded
from an uncommitted Phase 3 working tree; source hashes bind that evidence to
its implementation. The earlier Phase 2 commit alone does not contain this module.

## Delivered implementation and tooling

| Area | Files / delivered behavior |
| --- | --- |
| Public interfaces | `include/reduction.hpp`, `include/reduction_cub.hpp` |
| Independent reference and criteria | `src/reduction_cpu.cpp`: full-input FP64 sum/absolute sum, graph bounds and declared CUB accuracy target |
| Atomic baseline | `src/reduction_baseline.cu`: one block, strided FP32 partial sums and global atomic merge |
| Shared-memory tree | `src/reduction_shared.cu`: arbitrary block lengths with uniform barriers |
| Warp shuffle | `src/reduction_warp.cu`: partial-warp masks, register shuffles and shared warp sums |
| Multi-block sum | `src/reduction_two_stage.cu`: grid-stride partials, caller-owned workspace and a second reduction kernel |
| Library baseline | `src/reduction_cub.cu`: CUB FP32 sum, checked accumulator type and prequeried caller-owned temporary bytes |
| Correctness program | `tests/reduction_test.cpp`: 677 configured comparisons plus contract/rejection checks |
| Event benchmarking | `benchmarks/reduction_benchmark.cpp`, `scripts/run_reduction.py`: reproducible inputs, warm-ups, samples, errors, median/IQR, bandwidth and same-session ratios |
| Offline analysis | `scripts/summarize_reduction_cub.py`: provenance checks, raw-statistic recomputation, CSV and Matplotlib SVG/PNG plots |
| Validation archive | `scripts/validate_reduction.py`: direct suite, CTest, all four sanitizers for all five variants, immutable archive directories |
| Integration/documentation | `CMakeLists.txt`, `AGENTS.md`, `README.md`, `docs/reduction*.md` |

All original GEMM implementations, Phase 2 audit records, earlier reduction
kernels and experimental results are retained. Historical single-block ties
and slowdowns are not removed. There is no float4 reduction variant, tuning
sweep, automatic small-input dispatch, Softmax, Attention or Tensor Core work.

## Resume-ready wording and commit suggestion

- Implemented four FP32 CUDA sum-reduction variants from atomic baselines to
  warp-shuffle and multi-block two-stage designs; validated 677 configured
  comparisons against FP64 references, five CTests and 20 Compute Sanitizer runs.
- Measured 98.84%-99.05% of CUB throughput as per-length medians across three
  sessions on approximately 1-GiB inputs, with reproducible CUDA-event benchmarks
  and an observed 97.71%-99.17% envelope on an RTX 5070 Ti Laptop GPU.

Suggested commit title (not executed):

```text
Add validated FP32 CUDA reductions and reproducible CUB comparisons
```

## Packaging consolidation status

The numerical sources, CMake configuration, test program, benchmark executable,
validation runner and historical evidence are unchanged by this consolidation.
The new benchmark entry point replaces five wrappers without changing CUDA
event or numerical logic. Its metadata hashes the new file and writes to
`results/reduction/benchmarks/`. The archived validation remains evidence for
the unchanged numerical implementation. Separate user-run acceptance of the
consolidated entry is recorded below, without altering the numerical archive.

The active documentation set is now [design and usage](reduction.md),
[performance results](reduction_results.md), and this validation/review guide.
Previous report/design text and runner bytes remain recoverable from the
[source bundle](../results/reduction/archive/preconsolidation_sources.tar.gz).
Do not rewrite archived commands/hashes to point at the new filename, and do
not start Phase 4 or commit/push automatically.

## Consolidated runner acceptance

The user ran `--help`, selected `two_stage,cub`, and the default all-five mode.
Offline review checked actual files, not only terminal excerpts:

| Session under `results/reduction/benchmarks/` | Variants | Summary rows | Timed outputs | Result |
| --- | ---: | ---: | ---: | --- |
| `20261202T224810_993775Z` | 2 | 12 | 600 | Complete; all primary/common-target statuses PASS |
| `20261202T224821_062543Z` | 5 | 30 | 1500 | Complete; all primary/common-target statuses PASS |

Both use `runner_revision=consolidated_reduction_entry_v1`, exit code 0 and
`session_complete=true`. All six lengths have exactly 50 samples per selected
variant; medians recomputed from raw samples agree with the summaries. Source
and binary hashes are unchanged within each run and agree with the current
source snapshot. The benchmark SHA-256 remains
`c86436ca6ff0621c5cbc677eb7ac320f6d53a4d57cfacd7e0ccad0c4b2af187f`, matching
the previously validated implementation. CUB logs still report 3.0.1 with
float input/output/accumulation. No new GPU work was executed by this review.

This verifies the selected/default entry points, source-file lookup, result
directory creation, CSV coverage and completion bookkeeping on these cases.
It is a packaging acceptance check, not a new independent full sanitizer suite
or proof of unchanged latency. Do not mix these sessions into the previous
three large-input sessions or replace their ratios with favorable new rows.

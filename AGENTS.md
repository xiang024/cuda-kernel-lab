# CUDA Kernel Lab: agent instructions

## Scope and roadmap

This independent HPC project develops a modular CUDA C++ kernel library with
progressive optimization and reproducible performance analysis.

- Phase 0: Environment validation and CUDA smoke tests (completed).
- Phase 1: CPU reference, naive GEMM, and cuBLAS baseline (completed).
- Phase 2: Optimized GEMM kernels (completed).
- Phase 3: Parallel reduction (core implementation and final declared validation completed; optional tuning deferred).
- Phase 4: Numerically stable and online softmax.
- Phase 5: Memory-efficient attention.
- Phase 6: Optional Tensor Core and mixed-precision implementations.
- Phase 7: Roofline analysis, benchmarking, and technical documentation.

Stop after the Phase 3 final review. The user runs builds, tests, sanitizers and
performance experiments; do not execute new ones without an explicit request.
Do not tune kernels, add float4/automatic dispatch or begin Phase 4 automatically.
Keep prior kernels, experimental results and validation archives unchanged.

Final user-run archive:
`results/reduction/validation/20261202T193959_202945Z/`.
Its 22 checks passed: 677 direct numerical cases (573 rounded-reference bit
matches), five executed passing CTests and 20 sanitizer runs across five
variants. Memcheck reports zero leaks; racecheck reports zero displayed
hazards/errors/warnings at warning level. Source/test/benchmark hashes were
unchanged during validation and independently checked against the archive.
The benchmark hash matches all four Phase 3.5 performance sessions. This final
archive validates the current declared suite, not every possible input or all
historical binaries retroactively. See docs/reduction_validation.md#final-reviewed-evidence.

Performance evidence retains one five-variant session and three large
two-variant sessions, including 2700 audited timed outputs. Keep these cohorts
separate; retain slower/tied cases and do not claim stable 99% or measured DRAM
bandwidth. Offline aggregation/plots are allowed without new GPU runs.
Record CUB precision/version and caller-owned workspace. Its acceptance target
is the predeclared two-stage accuracy budget, not a theorem about CUB's graph.
Retain individual forward-bound statuses and the additional common-target
status; suppress CUB percentage for rows that fail the common target.
Preserve Phase 1 and Phase 2 implementations, results and validation records.
Validate each new kernel before
implementing the next optimization stage. Keep meaningful unsuccessful variants.

## Consolidated reduction maintenance

The user authorized runner/documentation consolidation only. Keep numerical
sources, tests, CMake configuration, binaries and original results unchanged.
Use scripts/run_reduction.py as the sole benchmark runner; --variants selects
implementations and the default selects all five. New sessions go under
results/reduction/benchmarks/. Validation and offline analysis retain their
separate scripts. The unified runner has separate user-run acceptance records:
results/reduction/benchmarks/20261202T224810_993775Z/ (two variants, 600 samples)
and 20261202T224821_062543Z/ (five variants, 1500 samples). Both are complete,
all primary/common-target statuses pass and the benchmark hash is unchanged.
Keep these packaging acceptance sessions separate from the earlier three-session
large-input performance cohort; they do not replace the 22-check validation archive.

Active documentation is docs/reduction.md (design/usage),
docs/reduction_results.md (performance) and docs/reduction_validation.md
(validation/final review). Exact previous runner/docs/README/AGENTS bytes and
hashes are retained in results/reduction/archive/preconsolidation_sources.tar.gz.
Old commands in archived metadata remain unchanged. Do not retain duplicate
stage entry points, rewrite historical provenance or start Phase 4 automatically.

## Permanent development rules

- Use C++17, CUDA C++, and CMake.
- Keep source code modular, readable, and maintainable.
- Use English comments and technical documentation.
- Implement one kernel version at a time.
- Prioritize numerical correctness before optimization.
- Explain important mathematical and CUDA implementation decisions.
- Handle non-divisible input sizes correctly.
- Check CUDA API calls and kernel launch errors.
- Use reproducible test inputs and random seeds.
- Compare GPU implementations against reference implementations.
- Never fabricate benchmark results.
- Use CUDA events for future GPU benchmarking.
- Separate kernel execution time from data transfer time.
- Record hardware and software configurations.
- Compare equivalent precision and computation modes.
- Do not copy entire external implementations.
- Do not install system packages or modify NVIDIA drivers.
- Do not commit or push changes without the user's approval.

## Technical documentation

See `docs/environment.md` for Phase 0 implementation decisions, validation
results, and environment limitations. See `docs/gemm_baseline.md` for Phase 1
decisions. Update these records for substantial changes.
See `docs/gemm_optimization.md` and `docs/gemm_optimization_results.md` for
Phase 2 design and measured results. Keep invalid timing sessions explicitly
marked and excluded from performance claims. GPU experiment scripts must share
the project advisory lock; do not run sanitizers/profilers during benchmarking.
Current GEMM production validation is `fp32_forward_v2_full`; see
`docs/validation_v2.md`. Require full elementwise FP64 references, an additional
norm check, sentinel initialization and alignment-preserving guards. CPU oracle
spot checks must never become an output acceptance mask. Historical output
numeric equality must not be relabeled bitwise equality without recorded bits.
Preserve validation-v1 snapshots only for the historical audit probe. Do not
overwrite historical results or claim stable 80% cuBLAS throughput; report the
independent audit cohorts and their different conditions. No hardware-counter
metrics may be claimed while Nsight counters are inaccessible.

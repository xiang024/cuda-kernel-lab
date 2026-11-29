# CUDA Kernel Lab: agent instructions

## Scope and roadmap

This independent HPC project develops a modular CUDA C++ kernel library with
progressive optimization and reproducible performance analysis.

- Phase 0: Environment validation and CUDA smoke tests (completed).
- Phase 1: CPU reference, naive GEMM, and cuBLAS baseline (completed).
- Phase 2: Optimized GEMM kernels (current scope).
- Phase 3: Parallel reduction.
- Phase 4: Numerically stable and online softmax.
- Phase 5: Memory-efficient attention.
- Phase 6: Optional Tensor Core and mixed-precision implementations.
- Phase 7: Roofline analysis, benchmarking, and technical documentation.

Stop after Phase 2 for user review. Do not implement later phases yet.
Preserve Phase 1 source baselines and results. Validate each new kernel before
implementing the next optimization stage. Keep meaningful unsuccessful variants.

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
Current production validation is `fp32_forward_v2_full`; see
`docs/validation_v2.md`. Require full elementwise FP64 references, an additional
norm check, sentinel initialization and alignment-preserving guards. CPU oracle
spot checks must never become an output acceptance mask. Historical output
numeric equality must not be relabeled bitwise equality without recorded bits.
Preserve validation-v1 snapshots only for the historical audit probe. Do not
overwrite historical results or claim stable 80% cuBLAS throughput; report the
independent audit cohorts and their different conditions. No hardware-counter
metrics may be claimed while Nsight counters are inaccessible.

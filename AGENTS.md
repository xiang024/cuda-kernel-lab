# CUDA Kernel Lab: agent instructions

## Scope and roadmap

This independent HPC project develops a modular CUDA C++ kernel library with
progressive optimization and reproducible performance analysis.

- Phase 0: Environment validation and CUDA smoke tests (completed).
- Phase 1: CPU reference, naive GEMM, and cuBLAS baseline (current scope).
- Phase 2: Optimized GEMM kernels.
- Phase 3: Parallel reduction.
- Phase 4: Numerically stable and online softmax.
- Phase 5: Memory-efficient attention.
- Phase 6: Optional Tensor Core and mixed-precision implementations.
- Phase 7: Roofline analysis, benchmarking, and technical documentation.

Stop after Phase 1 for user review. Do not implement later phases yet.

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

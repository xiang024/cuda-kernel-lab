#!/usr/bin/env python3
"""Run selected reduction implementations; preserve raw timings and environment."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading

from gpu_lock import acquire_gpu

ROOT = Path(__file__).resolve().parents[1]


def capture(command):
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=20)
        return {"command": command, "exit_code": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def telemetry(output, stop):
    query = ("timestamp,index,uuid,name,pstate,temperature.gpu,power.draw,power.limit,"
             "clocks.current.graphics,clocks.current.memory,utilization.gpu")
    with (output / "telemetry.csv").open("x") as stream, \
            (output / "telemetry_errors.log").open("x") as errors:
        header = True
        while not stop.is_set():
            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=" + query, "--format=csv"],
                    text=True, capture_output=True, timeout=5)
                if result.returncode:
                    errors.write(result.stderr + "\n")
                    errors.flush()
                else:
                    lines = result.stdout.splitlines()
                    if lines:
                        stream.write("\n".join(lines if header else lines[1:]) + "\n")
                        stream.flush()
                        header = False
            except (OSError, subprocess.TimeoutExpired) as error:
                errors.write(str(error) + "\n")
                errors.flush()
            stop.wait(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output", help="New directory; existing directories are refused")
    parser.add_argument("--binary", default="build/reduction_benchmark", help="Built benchmark executable")
    parser.add_argument("--warmup", type=int, default=10, help="Warm-ups per variant/length; at least 10")
    parser.add_argument("--iterations", type=int, default=50, help="Timed samples per variant/length; at least 30")
    parser.add_argument("--threads", type=int, default=256, help="Custom block size and common accuracy target; not CUB geometry")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic uint32 input seed")
    parser.add_argument("--sizes", default="256,4096,65536,1000003,4194305,16777216", help="Distinct positive lengths, comma separated")
    parser.add_argument("--variants", default="atomic_block,shared_tree,warp_shuffle,two_stage,cub",
                        help="Comma-separated atomic_block/shared_tree/warp_shuffle/two_stage/cub selections")
    args = parser.parse_args()
    if args.warmup < 10 or args.iterations < 30 or not 1 <= args.threads <= 1024:
        parser.error("Require warmup >= 10, iterations >= 30, threads 1..1024")
    if not 0 <= args.seed <= 0xffffffff:
        parser.error("seed must fit uint32")
    try:
        size_text = args.sizes.split(",")
        if any(not entry.isascii() or not entry.isdecimal() for entry in size_text):
            raise ValueError()
        sizes = [int(entry) for entry in size_text]
        if not sizes or any(n <= 0 for n in sizes) or len(set(sizes)) != len(sizes):
            raise ValueError()
    except ValueError:
        parser.error("sizes must be distinct positive integers separated by commas")
    variants = args.variants.split(",")
    if (len(set(variants)) != len(variants) or
            any(name not in ("atomic_block", "shared_tree", "warp_shuffle", "two_stage", "cub") for name in variants)):
        parser.error("variants must be distinct atomic_block/shared_tree/warp_shuffle/two_stage/cub names")
    binary = (ROOT / args.binary).resolve()
    if not binary.is_file():
        parser.error(f"Build the benchmark first: missing {binary}")
    output = ROOT / (args.output or (
        "results/reduction/benchmarks/" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")))
    gpu_lock = acquire_gpu()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output directory already exists; choose a new --output: {output}")

    sources = [ROOT / path for path in (
        "CMakeLists.txt", "include/reduction.hpp", "include/cuda_utils.cuh",
        "include/gpu_resources.cuh", "src/reduction_cpu.cpp", "src/reduction_baseline.cu",
        "include/reduction_cub.hpp", "src/reduction_cub.cu",
        "src/reduction_shared.cu", "src/reduction_warp.cu", "src/reduction_two_stage.cu",
        "benchmarks/reduction_benchmark.cpp",
        "scripts/run_reduction.py", "scripts/gpu_lock.py")]
    command = [str(binary), "--csv", str(output / "summary.csv"),
               "--samples", str(output / "samples.csv"),
               "--warmup", str(args.warmup), "--iterations", str(args.iterations),
               "--threads", str(args.threads), "--seed", str(args.seed), "--sizes", args.sizes,
               "--variants", args.variants]
    nvcc = shutil.which("nvcc") or "/usr/local/cuda-13.0/bin/nvcc"
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "runner_revision": "consolidated_reduction_entry_v1",
        "benchmark_command": command,
        "settings": vars(args),
        "binary_sha256_before": digest(binary),
        "source_sha256_before": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "tools": [capture(c) for c in (
            ["git", "rev-parse", "HEAD"], ["git", "status", "--short"],
            ["cat", "/etc/os-release"], ["cmake", "--version"], ["g++", "--version"],
            [nvcc, "--version"],
            ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv"])],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "timing_scope": {"atomic_block": "reset_plus_reduction",
                         "shared_tree": "direct_overwrite_reduction",
                         "warp_shuffle": "direct_overwrite_reduction",
                         "two_stage": "two_kernel_stages",
                         "cub": "cub_device_reduce_sum"},
        "cub_validation": "Same declared accuracy target as custom two_stage at --threads; not a theorem about the CUB internal graph. All variants report this additional common-target status.",
        "cub_precision": "float input/output and compile-time asserted float accumulator; no double accumulation, TF32, mixed-precision or reproducible-superaccumulator mode",
        "two_stage_geometry": "min(ceil(n/(8*threads)),4096) first-stage blocks; one final block; no allocation inside timing",
        "measurement_order": "Forward selected order on even iterations; reverse on odd. With 3+ variants rotate the start by floor(iteration/2) modulo variant count.",
        "quantiles": "linear interpolation at (N-1)*p; IQR = Q3-Q1",
        "telemetry_interval_seconds": 0.5,
        "telemetry_note": "All GPUs sampled; N/A fields are unavailable. Samples are coarse observations, not per-kernel measurements.",
        "gpu_settings": "No clocks, power limits, driver settings or profiling permissions changed.",
        "benchmark_exit_code": None,
        "session_complete": False,
    }
    cache = binary.parent / "CMakeCache.txt"
    if cache.is_file():
        shutil.copyfile(cache, output / "CMakeCache.txt")
        for line in cache.read_text().splitlines():
            if line.startswith("CUDA_LAB_CUB_INCLUDE_DIR:") and "=" in line:
                cub_root = Path(line.split("=", 1)[1])
                metadata["cub_header_root"] = str(cub_root)
                metadata["cub_header_sha256"] = {
                    name: digest(cub_root / name) for name in (
                        "cub/version.cuh", "cub/device/device_reduce.cuh",
                        "cub/device/dispatch/dispatch_reduce.cuh") if (cub_root / name).is_file()}
    environment = output / "environment.json"
    environment.write_text(json.dumps(metadata, indent=2) + "\n")
    stop = threading.Event()
    worker = threading.Thread(target=telemetry, args=(output, stop))
    print(f"Running reduction variants {args.variants}. Results: {output}", flush=True)
    worker.start()
    try:
        with (output / "benchmark.log").open("x") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        metadata["benchmark_exit_code"] = result.returncode
        if result.returncode:
            raise RuntimeError(f"Benchmark failed ({result.returncode}); see {output / 'benchmark.log'}")
        with (output / "summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        with (output / "samples.csv").open() as stream:
            samples = list(csv.DictReader(stream))
        expected = {(variant, n) for variant in variants for n in sizes}
        if (len(rows) != len(expected) or
                {(row["variant"], int(row["n"])) for row in rows} != expected or
                len(samples) != len(expected) * args.iterations or
                any(row["correctness"] != "PASS" for row in rows + samples) or
                any({int(row["iteration"]) for row in samples
                     if row["variant"] == variant and int(row["n"]) == n}
                    != set(range(args.iterations)) for variant, n in expected)):
            raise RuntimeError("Incomplete or failed results; session retained but not accepted")
        metadata["session_complete"] = True
        print("variant       n          median_ms    IQR_ms       effective_input_GB/s  speedup   CUB% target status")
        for row in rows:
            speedup = f"{float(row['speedup_vs_baseline']):.3f}x" if row['speedup_vs_baseline'] else "N/A"
            cub_pct = f"{float(row['cub_performance_pct']):.2f}" if row['cub_performance_pct'] else "N/A"
            print(f"{row['variant']:<13} {row['n']:>10} {float(row['median_ms']):12.6f} "
                  f"{float(row['iqr_ms']):12.6f} {float(row['effective_input_gbps']):21.5f} "
                  f"{speedup:>8} {cub_pct:>6} {row['common_accuracy_target_status']:>6} {row['correctness']}")
    except BaseException as error:
        metadata["error"] = str(error)
        raise
    finally:
        stop.set()
        worker.join()
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["binary_sha256_after"] = digest(binary) if binary.exists() else None
        metadata["source_sha256_after"] = {
            str(p.relative_to(ROOT)): digest(p) if p.exists() else None for p in sources}
        metadata["artifacts_unchanged"] = (
            metadata["source_sha256_before"] == metadata["source_sha256_after"] and
            metadata["binary_sha256_before"] == metadata["binary_sha256_after"])
        if not metadata["artifacts_unchanged"]:
            metadata["session_complete"] = False
        environment.write_text(json.dumps(metadata, indent=2) + "\n")
        gpu_lock.close()
    if not metadata["session_complete"]:
        raise RuntimeError("Session rejected; inspect environment.json")


if __name__ == "__main__":
    main()

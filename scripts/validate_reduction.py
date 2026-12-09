#!/usr/bin/env python3
"""Run and archive the reduction correctness and Compute Sanitizer validation suite."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

from gpu_lock import acquire_gpu

ROOT = Path(__file__).resolve().parents[1]
CASES = {"atomic_block": 127, "shared_tree": 127, "warp_shuffle": 127,
         "two_stage": 169, "cub": 127}
TESTS = {"reduction_baseline_correctness": "atomic_block",
         "reduction_shared_correctness": "shared_tree", "reduction_warp_correctness": "warp_shuffle",
         "reduction_two_stage_correctness": "two_stage", "reduction_cub_correctness": "cub"}
FILTER = r"^reduction_(baseline|shared|warp|two_stage|cub)_correctness$"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def atomic_text(path, contents):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(contents)
    temporary.replace(path)


def capture(command):
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=20)
        return {"command": command, "exit_code": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def program_summary(text, expected):
    matches = re.findall(r"^PASS: (\d+) numerical comparisons; (\d+) matched the once-rounded FP64 reference bits\.$",
                         text, re.MULTILINE)
    if len(matches) != 1 or int(matches[0][0]) != expected:
        raise ValueError(f"Expected one explicit {expected}-case PASS summary; rebuild if the suite is stale")
    cases, bitwise = map(int, matches[0])
    if not 0 <= bitwise <= cases or re.search(r"^FAIL:", text, re.MULTILINE):
        raise ValueError("Invalid or conflicting numerical summary")
    return {"observed_cases": cases, "rounded_reference_bitwise_matches": bitwise}


def sanitizer_summary(text, tool):
    if re.search(r"^=+\s*(?:warning|fatal|error):", text, re.MULTILINE | re.IGNORECASE):
        raise ValueError("Sanitizer emitted a diagnostic requiring review")
    generic = re.findall(r"ERROR SUMMARY:\s*(\d+) errors?", text)
    races = re.findall(r"RACECHECK SUMMARY:\s*(\d+) hazards? displayed\s*\((\d+) errors?,\s*(\d+) warnings?\)", text)
    if any(int(value) != 0 for value in generic) or any(int(v) != 0 for row in races for v in row):
        raise ValueError("Sanitizer reported errors, warnings or displayed hazards")
    if tool == "racecheck":
        if not races and not generic:
            raise ValueError("No recognized zero-error racecheck summary")
    elif not generic:
        raise ValueError("No explicit zero-error sanitizer summary")
    return {"sanitizer_zero_summary": True, "generic_error_summaries": len(generic),
            "racecheck_summaries": len(races)}


def stop_process_group(process):
    # Terminate only this command's new process group, including an instrumented
    # child. A timed-out sanitizer must not leave its CUDA process running.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def execute(command, logfile, timeout):
    environment = dict(os.environ, LC_ALL="C")
    started = time.monotonic()
    with logfile.open("x") as stream:
        stream.write("$ " + shlex.join(command) + "\n")
        stream.flush()
        process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            stop_process_group(process)
            stream.write(f"\nTIMEOUT after {timeout} seconds; process group terminated; exit={process.returncode}\n")
            raise TimeoutError(f"Command timed out; inspect {logfile}")
        except BaseException:
            stop_process_group(process)
            stream.write(f"\nINTERRUPTED; process group terminated; exit={process.returncode}\n")
            raise
        stream.write(f"\nExit code: {code}\n")
    return code, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--output", help="New directory; existing directories are refused")
    parser.add_argument("--sanitizer", default=shutil.which("compute-sanitizer") or
                        "/usr/local/cuda-13.0/bin/compute-sanitizer")
    parser.add_argument("--timeout", type=int, default=900, help="Seconds per validation command")
    args = parser.parse_args()
    build = (ROOT / args.build_dir).resolve()
    binary = build / "reduction_test"
    sanitizer = Path(args.sanitizer).resolve()
    ctest = shutil.which("ctest")
    if args.timeout <= 0 or not ctest or not binary.is_file() or not sanitizer.is_file():
        parser.error("Require a positive timeout, ctest, built reduction_test and compute-sanitizer")
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        parser.error("Configure and build reduction_test before validation")
    cache_values = {}
    for line in cache.read_text().splitlines():
        if "=" in line and not line.startswith(("#", "//")):
            key, value = line.split("=", 1)
            cache_values[key.split(":", 1)[0]] = value
    if Path(cache_values.get("CMAKE_HOME_DIRECTORY", "/")).resolve() != ROOT:
        parser.error("Build cache belongs to another source tree")

    output = ROOT / (args.output or ("results/reduction/validation/" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")))
    gpu_lock = acquire_gpu()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Refusing existing output directory: {output}")
    junit = output / "ctest.xml"
    checks = [{"name": "correctness_all", "command": [str(binary)], "expected_cases": sum(CASES.values())},
              {"name": "ctest_reduction", "expected_tests": len(TESTS), "command": [ctest, "--test-dir", str(build), "-R", FILTER,
                 "--output-on-failure", "--output-junit", str(junit)]}]
    for tool in ("memcheck", "initcheck", "racecheck", "synccheck"):
        for variant, count in CASES.items():
            command = [str(sanitizer), "--tool", tool, "--error-exitcode", "1", "--print-limit", "0"]
            if tool == "memcheck":
                command += ["--leak-check", "full"]
            if tool == "racecheck":
                command += ["--print-level", "warn"]
            command += [str(binary), "--variant", variant]
            checks.append({"name": f"{tool}_{variant}", "command": command, "tool": tool,
                           "variant": variant, "expected_cases": count})
    for check in checks:
        check.update(status="NOT_RUN", log=f"{check['name']}.log", exit_code=None)
    sources = [ROOT / "CMakeLists.txt", ROOT / "tests/reduction_test.cpp",
               ROOT / "include/cuda_utils.cuh", ROOT / "include/gpu_resources.cuh",
               ROOT / "scripts/validate_reduction.py", ROOT / "scripts/gpu_lock.py", cache]
    sources += sorted((ROOT / "src").glob("reduction*")) + sorted((ROOT / "include").glob("reduction*"))
    cub_root = Path(cache_values.get("CUDA_LAB_CUB_INCLUDE_DIR", "/nonexistent"))
    sources += [cub_root / name for name in ("cub/version.cuh", "cub/device/device_reduce.cuh",
                                            "cub/device/dispatch/dispatch_reduce.cuh")]
    snapshot = lambda: {str(p): digest(p) for p in sources}
    report = {"started_utc": now(), "finished_utc": None, "status": "RUNNING",
              "validation_complete": False, "required_checks": len(checks), "checks": checks,
              "source_sha256_before": snapshot(), "binary_sha256_before": digest(binary),
              "benchmark_binary_sha256_before": digest(build / "reduction_benchmark"),
              "gpu_settings": "Runner does not modify clock settings, power limits, drivers or profiling permissions",
              "locale_override": "LC_ALL=C for validation commands", "timeout_seconds": args.timeout}

    def save():
        atomic_text(output / "summary.json", json.dumps(report, indent=2) + "\n")
        stream = io.StringIO(newline="")
        fields = ["name", "status", "exit_code", "expected_cases", "observed_cases",
                  "expected_tests", "observed_tests", "rounded_reference_bitwise_matches",
                  "wall_seconds", "log", "reason"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(checks)
        atomic_text(output / "checks.csv", stream.getvalue())

    print(f"Validation archive: {output}\nPlanned checks: {len(checks)}; no performance measurement.", flush=True)
    failure = None
    try:
        save()
        shutil.copyfile(cache, output / "CMakeCache.txt")
        report["environment"] = [capture(command) for command in (
            ["git", "rev-parse", "HEAD"], ["git", "status", "--short"],
            ["cmake", "--version"], [str(sanitizer), "--version"],
            [cache_values.get("CMAKE_CUDA_COMPILER", "/usr/local/cuda-13.0/bin/nvcc"), "--version"],
            ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv"])]
        discovery = capture([ctest, "--test-dir", str(build), "--show-only=json-v1", "-R", FILTER])
        report["ctest_discovery"] = discovery
        if discovery.get("exit_code") != 0:
            raise RuntimeError("CTest discovery failed")
        tests = json.loads(discovery["stdout"])["tests"]
        if len(tests) != len(TESTS) or {test["name"] for test in tests} != set(TESTS):
            raise RuntimeError("Expected exactly five registered reduction tests; configure with BUILD_TESTING=ON")
        for test in tests:
            command = test.get("command", [])
            if (not command or Path(command[0]).resolve() != binary.resolve() or
                    command[1:] != ["--variant", TESTS[test["name"]]]):
                raise RuntimeError("CTest points to a different executable/variant")
        atomic_text(output / "ctest_discovery.json", discovery["stdout"])
        for index, check in enumerate(checks, 1):
            check.update(status="RUNNING", started_utc=now())
            save()
            print(f"[{index}/{len(checks)}] {check['name']} ...", flush=True)
            try:
                code, duration = execute(check["command"], output / check["log"], args.timeout)
                check.update(exit_code=code, wall_seconds=duration)
                if code:
                    raise RuntimeError(f"Nonzero exit code {code}")
                text = (output / check["log"]).read_text(errors="replace")
                if check["name"] == "ctest_reduction":
                    cases = list(ET.parse(junit).getroot().iter("testcase"))
                    if (len(cases) != len(TESTS) or {case.attrib.get("name") for case in cases} != set(TESTS)
                        or any(case.attrib.get("status", "run") not in ("run", "passed", "completed") for case in cases)
                        or any(case.find(tag) is not None for case in cases for tag in ("failure", "error", "skipped"))):
                        raise RuntimeError("CTest did not report five executed passing tests")
                    check["observed_tests"] = len(cases)
                else:
                    check.update(program_summary(text, check["expected_cases"]))
                    if check.get("tool"):
                        check.update(sanitizer_summary(text, check["tool"]))
                check.update(status="PASS", finished_utc=now())
                print(f"  PASS; log: {check['log']}", flush=True)
            except BaseException as error:
                check.update(status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAIL",
                             reason=str(error), finished_utc=now())
                raise
            finally:
                save()
    except BaseException as error:
        failure = error
        report["error"] = str(error) or type(error).__name__
    finally:
        report.update(finished_utc=now(), source_sha256_after=snapshot(), binary_sha256_after=digest(binary),
                      benchmark_binary_sha256_after=digest(build / "reduction_benchmark"))
        report["artifacts_unchanged"] = (report["source_sha256_before"] == report["source_sha256_after"] and
                                         report["binary_sha256_before"] == report["binary_sha256_after"] and
                                         report["benchmark_binary_sha256_before"] == report["benchmark_binary_sha256_after"])
        complete = failure is None and report["artifacts_unchanged"] and all(c["status"] == "PASS" for c in checks)
        report.update(validation_complete=complete, status="PASS" if complete else "INCOMPLETE_OR_FAILED")
        save()
        gpu_lock.close()
    print(f"Validation complete: {report['validation_complete']}; summary: {output / 'summary.json'}", flush=True)
    if not report["validation_complete"]:
        raise SystemExit(130 if isinstance(failure, KeyboardInterrupt) else 1)


if __name__ == "__main__":
    main()

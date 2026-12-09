#!/usr/bin/env python3
"""Run the full GEMM correctness, regression, and Compute Sanitizer validation suite."""
import argparse
from pathlib import Path
import subprocess
from gpu_lock import acquire_gpu

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--label', default='final')
parser.add_argument('--kernel')
parser.add_argument('--sanitizers', action='store_true')
parser.add_argument('--output', default='results/gemm/phase2_finalization/validation_v2')
parser.add_argument('--large', action='store_true', help='Untimed full-output 4096 correctness validation')
args = parser.parse_args()
gpu_lock = acquire_gpu()
logs = ROOT / args.output
if logs.exists():
    parser.error('Refusing to overwrite validation history; choose a new --output')
logs.mkdir(parents=True)

def run(command, name):
    path = logs / f'{name}.log'
    with path.open('w') as stream:
        stream.write('$ ' + ' '.join(map(str, command)) + '\n')
        stream.flush()
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        stream.write(f'\nExit code: {result.returncode}\n')
    print(f'{name}: exit={result.returncode}; {path.relative_to(ROOT)}', flush=True)
    print('\n'.join(path.read_text().splitlines()[-5:]), flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)

test = ['./build/gemm_optimized_test']
if args.kernel:
    test += ['--kernel', args.kernel]
run(test, args.label)
run(['./build/gemm_validation_regression'], 'regression')
if args.large:
    run(['./build/gemm_large_validation'], 'untimed_4096_correctness')
if args.sanitizers:
    run(['ctest', '--test-dir', 'build', '--output-on-failure'], 'ctest')
    for tool in ('memcheck', 'racecheck', 'synccheck'):
        command = ['/usr/local/cuda-13.0/bin/compute-sanitizer', '--tool', tool, '--error-exitcode', '1']
        if tool == 'memcheck':
            command += ['--leak-check', 'full']
        programs = ['gemm_test', 'gemm_optimized_test', 'gemm_validation_regression']
        if tool == 'memcheck': programs.insert(0, 'cuda_smoke_test')
        for program in programs:
            run(command + ['./build/' + program], tool + '_' + program)

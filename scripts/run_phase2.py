#!/usr/bin/env python3
"""Record one consistent all-kernel session, telemetry, and immutable baselines."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import threading
from gpu_lock import acquire_gpu

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output', default='results/gemm/phase2_finalization/new_measurement')
parser.add_argument('--warmup', type=int, default=10)
parser.add_argument('--iterations', type=int, default=30)
args = parser.parse_args()
gpu_lock = acquire_gpu()
if args.warmup < 0 or args.iterations < 2:
    parser.error('warmup must be nonnegative and iterations >=2')
output = ROOT / args.output
output.mkdir(parents=True, exist_ok=True)
combined = output / 'all_variants.csv'
if combined.exists():
    parser.error('Output already contains a session; select a new --output directory')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def capture(command):
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {'command': command, 'exit_code': result.returncode, 'output': result.stdout}

baseline_files = sorted((ROOT / 'results/gemm').glob('phase1_*'))
before = {str(p.relative_to(ROOT)): digest(p) for p in baseline_files}
source_files = [ROOT/'CMakeLists.txt']
for directory in ('include', 'src', 'tests', 'benchmarks', 'scripts'):
    source_files.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
metadata = {
    'started_utc': datetime.now(timezone.utc).isoformat(),
    'phase1_sha256_before': before,
    'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sorted(source_files)},
    'tools': [capture(c) for c in [
        ['git','rev-parse','HEAD'], ['git','status','--short'], ['cat','/etc/os-release'],
        ['cmake','--version'], ['g++','--version'], ['/usr/local/cuda-13.0/bin/nvcc','--version'],
        ['/usr/local/cuda-13.0/bin/ncu','--version'], ['/usr/local/cuda-13.0/bin/compute-sanitizer','--version'],
        ['nvidia-smi','--query-gpu=name,driver_version,compute_cap,memory.total','--format=csv'],
    ]],
    'settings': 'No clocks, power limits, driver settings, or profiling permissions changed.',
    'telemetry_interval_seconds': 0.5,
}
stop = threading.Event()

def telemetry():
    query = 'timestamp,name,pstate,temperature.gpu,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,utilization.gpu'
    with (output/'telemetry.csv').open('w') as stream, (output/'telemetry_errors.log').open('w') as errors:
        header = True
        while not stop.is_set():
            result = subprocess.run(['nvidia-smi','--id=0','--query-gpu='+query,'--format=csv'],
                                    text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result.returncode:
                errors.write(result.stderr)
                errors.flush()
            else:
                lines = result.stdout.splitlines()
                stream.write('\n'.join(lines if header else lines[1:])+'\n')
                stream.flush()
                header = False
            stop.wait(0.5)

command = ['./build/gemm_benchmark','--kernels','all','--phase2-suite',
           '--warmup',str(args.warmup),'--iterations',str(args.iterations),
           '--csv',str(combined.relative_to(ROOT))]
metadata['benchmark_command'] = command
worker = threading.Thread(target=telemetry)
worker.start()
try:
    with (output/'benchmark.log').open('w') as stream:
        result = subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    metadata['benchmark_exit_code'] = result.returncode
finally:
    stop.set()
    worker.join()
metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
metadata['phase1_sha256_after'] = {str(p.relative_to(ROOT)):digest(p) for p in baseline_files}
metadata['phase1_unchanged'] = metadata['phase1_sha256_before']==metadata['phase1_sha256_after']
(output/'environment.json').write_text(json.dumps(metadata,indent=2)+'\n')
if result.returncode:
    raise SystemExit(f'Benchmark failed ({result.returncode}); inspect {output / "benchmark.log"}')
assert metadata['phase1_unchanged'], 'Original Phase 1 files changed'
with combined.open() as stream:
    reader = csv.DictReader(stream)
    fields = reader.fieldnames
    rows = list(reader)
kernel_count = len(subprocess.check_output(['./build/gemm_benchmark','--list-kernels'],cwd=ROOT,text=True).splitlines())
assert len(rows)==8*kernel_count, f'Expected {8*kernel_count} results, got {len(rows)}'
for row in rows:
    assert row['correctness']==row['gpu_cross_correctness']=='PASS'
    assert row['validation_method']=='fp32_forward_v2_full'
    assert int(row['compared_elements'])==int(row['reference_elements'])==int(row['M'])*int(row['N'])
    assert int(row['element_failures'])==0
    samples = list(map(float,row['raw_ms'].split(';')))
    assert len(samples)==args.iterations
    assert abs(statistics.median(samples)-float(row['median_ms']))<1e-6
stages = sorted({r['stage'] for r in rows if r['stage'] not in ('phase1','baseline')})
for stage in ['00_baselines']+stages:
    selected = [r for r in rows if r['stage'] in ('phase1','baseline',stage)]
    with (output/(stage+'.csv')).open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
print(f'PASS: {len(rows)} measured results, {len(stages)} stage CSVs, original Phase 1 files unchanged.',flush=True)
print(f'Results: {output.relative_to(ROOT)}',flush=True)

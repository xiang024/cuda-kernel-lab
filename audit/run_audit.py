#!/usr/bin/env python3
"""Independent fresh-process replication; no system changes or old-result writes."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--output',default='results/gemm/phase2_audit/run_01')
parser.add_argument('--sessions',type=int,default=5)
parser.add_argument('--blocked',action='store_true',help='Independent replay of original consecutive/resident-output timing policy')
args=parser.parse_args()
if args.sessions<5:parser.error('At least five independent sessions are required')
folder=ROOT/args.output
if folder.exists():parser.error('Refusing to overwrite audit results; choose a new --output')
folder.mkdir(parents=True)
lock=open('/tmp/cuda-kernel-lab-gpu.lock','a')
print('Waiting for exclusive project GPU experiment lock...',flush=True)
fcntl.flock(lock,fcntl.LOCK_EX)
print('Audit acquired GPU experiment lock.',flush=True)

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
old_files=[p for p in (ROOT/'results/gemm').rglob('*') if p.is_file() and 'phase2_audit' not in p.parts]
protected=[ROOT/p for p in ('src/gemm_kernels.cu','src/gemm_naive.cu','src/gemm_cpu.cpp',
    'src/gemm_cublas.cpp','src/gemm_validation.cpp','benchmarks/gemm_benchmark.cpp','CMakeLists.txt')]+old_files
before={str(p.relative_to(ROOT)):digest(p) for p in protected}
meta={'started_utc':datetime.now(timezone.utc).isoformat(),'protected_sha256_before':before,
      'audit_source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'audit').glob('*') if p.is_file()},
      'audit_binary_sha256':digest(ROOT/'build-audit/gemm_performance_audit'),
      'commands':[],'sessions':[],'method':('blocked_reuse' if args.blocked else 'interleaved_poisoned'),
      'settings':'No GPU clocks, power limits, drivers, packages or profiling permissions changed.',
      'environment_controls':{k:os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE','CUBLAS_WORKSPACE_CONFIG','CUBLAS_DEFAULT_MATH_MODE')}}
env=os.environ.copy()
# Do not silently undo an externally imposed TF32 override.
if env.get('NVIDIA_TF32_OVERRIDE')=='0':
    raise SystemExit('NVIDIA_TF32_OVERRIDE=0 would disable the requested TF32 control; use an explicit unrestricted child environment if intended.')
stop=threading.Event()
context={'session':'preflight'}

def telemetry():
    query='timestamp,name,driver_version,pstate,temperature.gpu,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,utilization.gpu'
    with (folder/'telemetry.csv').open('w') as out,(folder/'telemetry_errors.log').open('w') as errors:
        header=True
        while not stop.is_set():
            session=context['session']
            host_us=time.time_ns()//1000
            r=subprocess.run(['nvidia-smi','--id=0','--query-gpu='+query,'--format=csv'],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if r.returncode:errors.write(r.stderr);errors.flush()
            else:
                lines=r.stdout.splitlines()
                if header:out.write('session,host_timestamp_us,'+lines[0]+'\n');header=False
                for line in lines[1:]:out.write(str(session)+','+str(host_us)+','+line+'\n')
                out.flush()
            stop.wait(.5)

def run(command,label):
    print('Starting '+label,flush=True)
    path=folder/(label+'.log')
    with path.open('w') as out:
        out.write('$ '+' '.join(command)+'\n');out.flush()
        r=subprocess.run(command,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        out.write('\nExit code: '+str(r.returncode)+'\n')
    meta['commands'].append({'label':label,'command':command,'exit_code':r.returncode})
    print(label+': exit='+str(r.returncode),flush=True)
    print('\n'.join(path.read_text().splitlines()[-4:]),flush=True)
    return r.returncode

worker=threading.Thread(target=telemetry)
worker.start()
try:
    run(['./build-audit/original_validator_probe'],'old_validator_probe')
    code=run(['./build-audit/gemm_performance_audit',str((folder/'preflight').relative_to(ROOT)),'1','--check-only'],'preflight')
    if code:raise RuntimeError('Independent preflight failed; benchmark sessions were not started')
    code=run(['/usr/local/cuda-13.0/bin/compute-sanitizer','--tool','memcheck','--leak-check','full','--error-exitcode','1',
              './build-audit/gemm_performance_audit',str((folder/'memcheck').relative_to(ROOT)),'1','--check-only'],'memcheck')
    if code:raise RuntimeError('Audit preflight memcheck failed')
    for session in range(1,args.sessions+1):
        context['session']=str(session)
        start=datetime.now(timezone.utc).isoformat()
        command=['./build-audit/gemm_performance_audit',str((folder/f'session_{session:02}').relative_to(ROOT)),str(session)]
        if args.blocked:command.append('--blocked')
        code=run(command,f'session_{session:02}')
        meta['sessions'].append({'session':session,'started_utc':start,'finished_utc':datetime.now(timezone.utc).isoformat(),'exit_code':code})
        (folder/'progress.json').write_text(json.dumps(meta['sessions'],indent=2)+'\n')
        context['session']='cooldown'
        if session<args.sessions:time.sleep(5)
finally:
    stop.set();worker.join()
    meta['finished_utc']=datetime.now(timezone.utc).isoformat()
    meta['protected_sha256_after']={str(p.relative_to(ROOT)):digest(p) for p in protected}
    meta['original_sources_and_results_unchanged']=before==meta['protected_sha256_after']
    (folder/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
print('All attempted sessions retained. Original source/result files unchanged: '+str(meta['original_sources_and_results_unchanged']),flush=True)
if not meta['original_sources_and_results_unchanged']:raise SystemExit(1)
if len(meta['sessions'])!=args.sessions or any(s['exit_code'] for s in meta['sessions']):raise SystemExit(1)

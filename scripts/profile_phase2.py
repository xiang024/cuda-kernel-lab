#!/usr/bin/env python3
"""Attempt Nsight counters; record permission failures without changing settings."""
import argparse
import json
from pathlib import Path
import subprocess
from gpu_lock import acquire_gpu

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output', default='results/gemm/phase2/profiling')
parser.add_argument('--size', type=int, default=1024)
args = parser.parse_args()
gpu_lock = acquire_gpu()
folder = ROOT / args.output
folder.mkdir(parents=True, exist_ok=True)
records = []
kernels = [('naive','gemm_naive_kernel'), ('strided','access_kernel'), ('coalesced','access_kernel'),
           ('shared32','shared_kernel'), ('reg1d64','reg1d_kernel'), ('reg2d128','reg2d_kernel'),
           ('vector128','reg2d_kernel'), ('bank128','reg2d_kernel'), ('warp128','warp_kernel'), ('double128','warp_kernel')]
for name, symbol in kernels:
    log = folder / (name+'.log')
    command = ['/usr/local/cuda-13.0/bin/ncu','--clock-control','none',
               '--section','SpeedOfLight','--section','MemoryWorkloadAnalysis',
               '--section','Occupancy','--section','WarpStateStats','--section','LaunchStats',
               '--section','SchedulerStats','--section','SourceCounters',
               '--kernel-name','regex:'+symbol,'--launch-count','1','--csv','--log-file',str(log),
               './build/gemm_benchmark','--kernels',name,
               '--m',str(args.size),'--n',str(args.size),'--k',str(args.size),
               '--warmup','0','--iterations','2','--csv','build/profile_'+name+'.csv']
    with (folder/(name+'_target.log')).open('w') as stream:
        result = subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    text = log.read_text() if log.exists() else ''
    records.append({'kernel':name,'command':command,'exit_code':result.returncode,
                    'permission_blocked':'ERR_NVGPUCTRPERM' in text})
    (folder/'status.json').write_text(json.dumps(records,indent=2)+'\n')
    print(f'{name}: Nsight exit={result.returncode}; {log.relative_to(ROOT)}',flush=True)
    if result.returncode:
        print(text,flush=True)
        raise SystemExit(2 if 'ERR_NVGPUCTRPERM' in text else result.returncode)

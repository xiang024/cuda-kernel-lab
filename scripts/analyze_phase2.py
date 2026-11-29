#!/usr/bin/env python3
"""Validate measured CSVs and export complete tables and static comparison charts."""
import argparse
import csv
import math
import json
import os
from pathlib import Path
import statistics

os.environ.setdefault('MPLCONFIGDIR','/tmp/cuda-kernel-lab-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--session', default='results/gemm/phase2/session_final')
parser.add_argument('--output', help='Fresh directory for derived tables/charts; historical artifacts are read-only')
args = parser.parse_args()
folder = ROOT / args.session
if (folder/'INVALID.md').exists():
    raise SystemExit('This session is marked invalid and must not be used for performance claims.')
if not (folder/'environment.json').exists():
    raise SystemExit('Session is not complete: wait for run_phase2.py to finish.')
destination=ROOT/args.output if args.output else folder/'analysis'
if destination.exists():raise SystemExit('Analysis output exists; select a fresh --output directory')
destination.mkdir(parents=True)
metadata=json.loads((folder/'environment.json').read_text())
assert metadata['benchmark_exit_code']==0 and metadata['phase1_unchanged']
with (folder/'all_variants.csv').open() as stream:
    rows = list(csv.DictReader(stream))
shapes = list(dict.fromkeys((r['M'],r['N'],r['K']) for r in rows))
names = list(dict.fromkeys(r['kernel'] for r in rows))
lookup = {(r['kernel'],r['M'],r['N'],r['K']):r for r in rows}
assert len(rows)==len(shapes)*len(names)
for r in rows:
    assert r['correctness']==r['gpu_cross_correctness']=='PASS'
    if r.get('validation_method')=='fp32_forward_v2_full':
        assert int(r['compared_elements'])==int(r['reference_elements'])==int(r['M'])*int(r['N'])
        assert int(r['element_failures'])==0
    operations = 2*int(r['M'])*int(r['N'])*int(r['K'])
    ms = float(r['median_ms'])
    samples = sorted(map(float,r['raw_ms'].split(';')))
    def quantile(q):
        x=q*(len(samples)-1)
        low=int(x)
        return samples[low]+(x-low)*(samples[min(low+1,len(samples)-1)]-samples[low])
    assert math.isclose(statistics.median(samples),ms,rel_tol=1e-8)
    assert math.isclose(quantile(.75)-quantile(.25),float(r['iqr_ms']),abs_tol=1e-7)
    assert math.isclose(float(r['gflops']),operations/(ms*1e6),rel_tol=1e-8)
    assert math.isclose(float(r['tflops']),float(r['gflops'])/1000,rel_tol=1e-8)
    shape=(r['M'],r['N'],r['K'])
    naive=lookup[('naive',*shape)]
    cublas=lookup[('cublas',*shape)]
    assert math.isclose(float(r['speedup_over_naive']),float(naive['median_ms'])/ms,rel_tol=1e-8)
    assert math.isclose(float(r['cublas_percent']),100*float(cublas['median_ms'])/ms,rel_tol=1e-8)
    assert float(r['relative_frobenius_error'])<=float(r['relative_tolerance'])<=1e-4

best=[]
for shape in shapes:
    candidates=[lookup[(name,*shape)] for name in names if name not in ('naive','strided','cublas')]
    best.append(min(candidates,key=lambda r:float(r['median_ms'])))
with (destination/'best_by_shape.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(best)

lines=['# Complete Phase 2 measured comparisons','',
       'Source session: `'+str(folder.relative_to(ROOT))+'`.','',
       'Generated from the saved all-variant session. Each timing is an event interval in milliseconds.',
       'IQR is Q75-Q25. Validation scopes and versions below describe the saved data, not a retroactive revalidation.',
       'Best-by-shape selection is exploratory on this measured suite, not an independent validation dataset.','']
methods=sorted({r.get('validation_method','legacy_v1') for r in rows})
lines += ['Validation methods: `'+', '.join(methods)+'`.','',
          'Legacy v1: CPU error metrics use full or 128 sampled outputs as recorded. A zero numeric difference did not measure bitwise identity.',
          'V2: all outputs are checked against a complete FP64 CPU/device reference; `cpu_reference_elements` records CPU coverage.',
          'The full device reference is CPU spot-checked; those spots are not an output acceptance mask.','']
for shape in shapes:
    lines += ['## M x N x K = '+' x '.join(shape),'',
              '| Kernel | Median ms | IQR ms | GFLOPS | TFLOPS | Speedup / naive | cuBLAS % | Reference max abs | Reference relative norm | Path | Status |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for name in names:
        r=lookup[(name,*shape)]
        lines.append(f"| {name} | {float(r['median_ms']):.6f} | {float(r['iqr_ms']):.6f} | {float(r['gflops']):.2f} | {float(r['tflops']):.3f} | {float(r['speedup_over_naive']):.2f}x | {float(r['cublas_percent']):.2f} | {float(r['max_absolute_error']):.6e} | {float(r['relative_frobenius_error']):.6e} | {r['execution_path']} | {r['correctness']} |")
    lines += ['']
(destination/'complete_comparisons.md').write_text('\n'.join(lines)+'\n')
charts = destination / 'charts'
charts.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.25})
square=[s for s in shapes if s[0]==s[1]==s[2]]
fig,ax=plt.subplots(figsize=(11,6))
for name in names:
    values=[float(lookup[(name,*s)]['tflops']) for s in square]
    ax.plot([int(s[0]) for s in square],values,marker='o',label=name,linewidth=1.5)
ax.set(xlabel='Square matrix dimension',ylabel='FP32 TFLOPS',title='Measured GEMM throughput (no TF32)')
ax.set_xscale('log',base=2)
ax.set_xticks([int(s[0]) for s in square],labels=[s[0] for s in square])
ax.legend(ncol=3,fontsize=8)
fig.tight_layout()
for suffix in ('svg','png'): fig.savefig(charts/f'square_throughput.{suffix}',dpi=180)
plt.close(fig)

data=np.array([[float(lookup[(name,*s)]['cublas_percent']) for s in shapes] for name in names])
fig,ax=plt.subplots(figsize=(13,8))
im=ax.imshow(data,aspect='auto',cmap='viridis',vmin=0,vmax=max(100,float(data.max())))
ax.grid(False)
ax.set_xticks(range(len(shapes)),labels=['x'.join(s) for s in shapes],rotation=35,ha='right')
ax.set_yticks(range(len(names)),labels=names)
for i in range(len(names)):
    for j in range(len(shapes)):
        ax.text(j,i,f'{data[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if data[i,j]<50 else 'black')
ax.set_title('Throughput as percentage of same-session cuBLAS FP32 pedantic')
fig.colorbar(im,ax=ax,label='cuBLAS performance (%)')
fig.tight_layout()
for suffix in ('svg','png'): fig.savefig(charts/f'cublas_percentage.{suffix}',dpi=180)
plt.close(fig)

shape=('4096','4096','4096')
values=[float(lookup[(name,*shape)]['median_ms']) for name in names]
iqr=[float(lookup[(name,*shape)]['iqr_ms']) for name in names]
fig,ax=plt.subplots(figsize=(12,7))
ax.barh(names,values,color='#2878a8')
ax.scatter(values,names,marker='|',color='black',label='Median')
ax.set_xscale('log')
ax.invert_yaxis()
ax.set(xlabel='Median latency (ms, logarithmic scale)',title='4096 cubed: all retained experiments')
for i,(v,q) in enumerate(zip(values,iqr)): ax.text(v*1.03,i,f'{v:.3f} ms; IQR {q:.3f}',va='center',fontsize=8)
ax.set_xlim(right=max(values)*5)
fig.tight_layout()
for suffix in ('svg','png'): fig.savefig(charts/f'latency_4096.{suffix}',dpi=180)
plt.close(fig)
print(f'Validated {len(rows)} rows; generated complete tables and three SVG/PNG charts.')
for r in best:
    print('x'.join(r[k] for k in ('M','N','K')),r['kernel'],r['median_ms'],r['speedup_over_naive'],r['cublas_percent'])

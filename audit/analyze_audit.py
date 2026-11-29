#!/usr/bin/env python3
"""Verify raw independent audit statistics; report all successes and failures."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--run',default='results/gemm/phase2_audit/run_03')
args=parser.parse_args()
folder=ROOT/args.run
if not (folder/'manifest.json').exists():raise SystemExit('Audit is still running; no completed manifest found')
manifest=json.loads((folder/'manifest.json').read_text())
assert manifest['original_sources_and_results_unchanged']
session_ids=[entry['session'] for entry in manifest['sessions']]
assert len(session_ids)>=5
rows=[];checks=[];block_orders=[]
for entry in manifest['sessions']:
    session=entry['session']
    path=folder/f'session_{session:02}'
    with (path/'results.csv').open() as stream:session_rows=list(csv.DictReader(stream))
    with (path/'samples.csv').open() as stream:raw=list(csv.DictReader(stream))
    with (path/'checks.csv').open() as stream:session_checks=list(csv.DictReader(stream))
    assert entry['exit_code']==0
    assert len(session_rows)==24 and len(raw)==720
    for r in session_rows:
        subset=[v for v in raw if all(v[k]==r[k] for k in ('session','M','N','K','implementation'))]
        samples=sorted(float(v['ms']) for v in subset)
        assert len(samples)==30 and int(r['warmup'])>=10
        def q(frac):
            index=frac*(len(samples)-1);lo=int(index);hi=min(lo+1,len(samples)-1)
            return samples[lo]+(index-lo)*(samples[hi]-samples[lo])
        assert math.isclose(statistics.median(samples),float(r['median_ms']),rel_tol=1e-9)
        assert math.isclose(q(.75)-q(.25),float(r['iqr_ms']),abs_tol=1e-8)
        assert math.isclose(min(samples),float(r['min_ms']),rel_tol=1e-9)
        assert math.isclose(max(samples),float(r['max_ms']),rel_tol=1e-9)
        if r['implementation']!='cublas_tf32':assert r['status']=='PASS'
    for r in session_checks:
        assert int(r['gpu_elements'])==int(r['M'])*int(r['N'])
        assert int(r['nonfinite'])==0
        if r['implementation']!='cublas_tf32':assert r['status']=='PASS'
    for shape in {(r['M'],r['N'],r['K']) for r in session_rows}:
        selected=[r for r in session_rows if (r['M'],r['N'],r['K'])==shape]
        assert len({r['input_a_fnv64'] for r in selected})==len({r['input_b_fnv64'] for r in selected})==1
        orders=[tuple(x['implementation'] for x in sorted([v for v in raw if (v['M'],v['N'],v['K'])==shape and int(v['round'])==round],key=lambda v:int(v['position']))) for round in range(30)]
        if session_rows[0].get('schedule','interleaved_poisoned')!='blocked_reuse':assert len(set(orders))>1
    rows.extend(session_rows);checks.extend(session_checks)
    if session_rows[0].get('schedule')=='blocked_reuse':
        block_orders.append(tuple(r['implementation'] for r in sorted(
            [r for r in raw if r['M']==r['N']==r['K']=='4096' and r['round']=='0'],key=lambda r:int(r['position']))))
assert len(rows)==24*len(session_ids)
if block_orders:assert len(set(block_orders))>1
with (folder/'all_results.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

names=['naive','bank128_k32','cublas_pedantic','cublas_fp32_no_tf32','cublas_default','cublas_tf32']
shape=('4096','4096','4096')
by_session=[]
for session in session_ids:
    selected={r['implementation']:r for r in rows if int(r['session'])==session and (r['M'],r['N'],r['K'])==shape}
    row={'session':session}
    for name in names:row[name+'_ms']=float(selected[name]['median_ms'])
    bank=row['bank128_k32_ms']
    row['speedup_over_naive']=row['naive_ms']/bank
    for name in names[2:]:row['bank_percent_of_'+name]=100*row[name+'_ms']/bank
    by_session.append(row)
with (folder/'4096_session_ratios.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(by_session[0]));writer.writeheader();writer.writerows(by_session)
ratios=[r['bank_percent_of_cublas_pedantic'] for r in by_session]
summary={'completed_sessions':len(session_ids),'completed_measurements':len(rows),'full_gpu_comparison_records':len(checks),
         'schedule':manifest['method'],
         'original_reported_ratio':81.92122795,'ratio_median_percent':statistics.median(ratios),
         'ratio_min_percent':min(ratios),'ratio_max_percent':max(ratios),
         'sessions_at_or_above_original':sum(x>=81.92122795 for x in ratios),
         'strict_fp32_failed_rows':sum(r['status']!='PASS' for r in rows if r['implementation']!='cublas_tf32'),
         'tf32_failed_mode_criteria_rows':sum(r['status']!='PASS' for r in rows if r['implementation']=='cublas_tf32'),
         'all_old_sources_results_unchanged':manifest['original_sources_and_results_unchanged']}
with (folder/'telemetry.csv').open() as stream:telemetry=list(csv.DictReader(stream,skipinitialspace=True))
summary['telemetry']={}
for session in session_ids:
    observed=[r for r in telemetry if r['session']==str(session)]
    values={}
    for name in ('temperature.gpu','power.draw [W]','clocks.current.graphics [MHz]','clocks.current.memory [MHz]'):
        numbers=[float(r[name].split()[0]) for r in observed if r[name]!='[N/A]']
        values[name]={'min':min(numbers),'max':max(numbers)}
    values['observations']=len(observed);summary['telemetry'][str(session)]=values
(folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

lines=['# Independent audit: all measured results','',
       'Source: `'+str(folder.relative_to(ROOT))+'`. '+str(len(session_ids))+' fresh-process sessions; 10 warm-ups and 30 timed rounds per mode/shape.',
       ('Measurement block order varies across sessions; resident outputs are reused within each block.' if block_orders else 'Timing order changes each round; output is poisoned before each timed launch.'),
       'Values below retain every validation failure; TF32 is a different-precision diagnostic control.',
       'Errors compare complete GPU outputs with the independently configured pedantic anchor. CPU scopes are explicit in raw CSV.','']
for session in session_ids:
    lines+=['## Session '+str(session),'']
    for shape in [('4096','4096','4096'),('1024','1024','1024'),('2048','2048','2048'),('513','769','257')]:
        lines+=['### '+' x '.join(shape),'',
                '| Implementation | Median ms | IQR ms | Min ms | Max ms | TFLOPS | GPU max abs | GPU relative norm | Mode criteria | FP32 criteria |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |']
        for name in names:
            r=next(r for r in rows if int(r['session'])==session and r['implementation']==name and (r['M'],r['N'],r['K'])==shape)
            lines.append(f"| {name} | {float(r['median_ms']):.6f} | {float(r['iqr_ms']):.6f} | {float(r['min_ms']):.6f} | {float(r['max_ms']):.6f} | {float(r['tflops']):.4f} | {float(r['gpu_max_abs']):.6e} | {float(r['gpu_relative_frobenius']):.6e} | {r['status']} | {r['gpu_fp32_criteria']} |")
        lines+=['']
(folder/'complete_results.md').write_text('\n'.join(lines)+'\n')

os.environ.setdefault('MPLCONFIGDIR','/tmp/cuda-kernel-lab-audit-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4.5))
ax.plot(session_ids,ratios,'o-',label='Independent session ratio')
ax.axhline(81.92122795,color='tab:red',linestyle='--',label='Original 81.92%')
ax.axhline(statistics.median(ratios),color='tab:green',linestyle=':',label='Audit session median')
ax.set(xlabel='Fresh-process session',ylabel='bank128_k32 / cuBLAS pedantic performance (%)',title='4096 cubed: independent replication')
ax.set_xticks(session_ids);ax.grid(alpha=.3);ax.legend();fig.tight_layout()
fig.savefig(folder/'replication_ratios.svg');fig.savefig(folder/'replication_ratios.png',dpi=180);plt.close(fig)
print(json.dumps(summary,indent=2))
for row in by_session:print(row)

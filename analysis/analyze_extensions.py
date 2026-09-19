"""Independent audit of stored extension results. No trajectory is simulated."""
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime
import csv,hashlib,json,math,random,statistics,sys
import numpy as np
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'extension_analysis';HERE.mkdir(exist_ok=True)
EXT=ROOT/'extension';PILOT=EXT/'ehss_pilot';LARGE=EXT/'ehss_large_candidates'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=2e-10,abs_tol=2e-9),(a,b)
def write(name,obj):(HERE/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def writecsv(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

manifest=read(ROOT/'provenance/record_manifest.json')['extensions']
inventory=[dict(path=n,**v) for entries in manifest.values() for n,v in entries.items()]
for record in inventory:
    p=EXT/record['path'];assert p.stat().st_size==record['bytes'] and sha(p)==record['sha256'],record['path']
print('Retained extension records verified:',len(inventory),flush=True)

metadata={r['id']:r for r in read(LARGE/'input_metadata.json')}
input_checks=[]
for sid,r in metadata.items():
    p=LARGE/'inputs'/f'{sid}.xyz';lines=p.read_text().splitlines()
    assert sha(p)==r['xyz_sha256'] and int(lines[0])==r['atoms'] and len(lines)==r['atoms']+2
    counts=Counter(x.split()[0] for x in lines[2:]);assert not {'H','D'}&counts.keys()
    input_checks.append(dict(id=sid,atoms=r['atoms'],sha256=sha(p),elements=dict(counts)))

refobj=read(LARGE/'references.json');refs={r['id']:r['primary']['mean'] for r in refobj['summary']}
refvalues={};refseeds=set();reference_checks=[]
for sid,mean in refs.items():
    d=read(LARGE/'references_hi32'/sid/'results.json');rec=d['records'][0]
    assert d['settings']['rays']==131072 and d['settings']['repeats']==32 and d['settings']['max_collisions']==4096
    assert rec['input_sha256']==metadata[sid]['xyz_sha256']
    vals=[r['ehss']['ehss_angstrom2'] for r in rec['runs']]
    assert len(vals)==32;close(statistics.mean(vals),mean)
    refvalues[sid]=np.array(vals);seeds=[r['seed'] for r in rec['runs']]
    assert len(set(seeds))==32 and not refseeds.intersection(seeds);refseeds.update(seeds)
    relative_half=100*t.ppf(.975,31)*statistics.stdev(vals)/math.sqrt(32)/mean
    old=next(r['primary'] for r in refobj['summary'] if r['id']==sid)
    close(relative_half,old['half95_percent'])
    tail=max(100*r['ehss']['tail_bound_angstrom2']/r['ehss']['ehss_angstrom2'] for r in rec['runs'])
    close(tail,old['max_tail_percent'])
    reference_checks.append(dict(id=sid,mean=mean,relative_half95_pct=relative_half,max_tail_pct=tail,
        compute_s=rec['timings']['all_replicates_with_setup_s'],warmup_s=d['warmup_s'],preoutput_s=d['elapsed_before_output_s']))

def bootstrap(errors,seed):
    rng=random.Random(seed);n=len(errors);sq=[float(x*x) for x in errors]
    samples=sorted(math.sqrt(sum(sq[rng.randrange(n)] for _ in range(n))/n) for _ in range(10000))
    def quantile(q):
        pos=9999*q;lo=int(pos);return samples[lo]*(1-pos+lo)+samples[lo+1]*(pos-lo)
    return quantile(.025),quantile(.975)

allseeds=set();cells_out=[];jobs_out=[];protocol_checks=[];screen_seedsets={};cross_screen_overlaps=[]
for protocol_file in ('panel_protocol.json','candidate_protocol.json','candidate_protocol_v3.json'):
    p=PILOT/protocol_file;protocol=read(p);digest=sha(p)
    assert digest==p.with_suffix('.sha256').read_text().split()[0]
    pid=protocol['protocol_id'];root=PILOT/'runs'/pid/'panel_screen'
    refpath=PILOT/protocol['reference']['json'];ref={r['id']:r['primary']['mean'] for r in read(refpath)['summary']}
    table={(r['id'],int(r['rays_per_replicate'])):r for r in csv.DictReader((root/'analysis.csv').open())}
    cells=defaultdict(list);seedset=set();starts=[];ends=[];paths=sorted(root.glob('*/rays_*/trial_*/runner_job.json'))
    expected=720 if protocol_file.startswith('panel') else 150
    assert len(paths)==expected
    for path in paths:
        manifest=read(path);job=manifest['job'];sid=job['structure_id'];n=job['rays_per_replicate']
        assert manifest['returncode']==0 and manifest['protocol_sha256']==digest
        assert manifest['source_commit']=='69ebb9cc9069fd6dec427220eb5d64c73c633b5d'
        d=read(path.parent/'results.json');rec=d['records'][0];s=d['settings'];runs=rec['runs']
        assert s['method']=='ehss' and s['threads']==1 and s['rays']==n and s['repeats']==3
        assert s['seed']==job['base_seed'] and s['max_collisions']==protocol['source']['cli_protocol']['max_collisions']
        assert rec['input_sha256']==manifest['input_sha256']
        if sid in metadata:assert rec['input_sha256']==metadata[sid]['xyz_sha256'] and rec['selected_atoms']==metadata[sid]['atoms']
        seeds=[r['seed'] for r in runs];assert seeds==[(job['base_seed']+104729*k)%2**32 for k in range(3)]
        assert not seedset.intersection(seeds);seedset.update(seeds)
        vals=[r['ehss']['ehss_angstrom2'] for r in runs];mean=statistics.mean(vals)
        tail=statistics.mean(r['ehss']['tail_bound_angstrom2'] for r in runs)
        close(mean,rec['summary']['ehss_angstrom2']['mean']);close(tail,rec['summary']['ehss_tail_bound_mean_angstrom2'])
        for r in runs:
            assert sum(r['ehss']['collision_histogram'])==n
            close(sum(r['ehss']['collision_contribution_angstrom2']),r['ehss']['ehss_angstrom2'])
        error=100*(mean-ref[sid])/ref[sid];tailpct=100*tail/mean
        cells[sid,n].append((error,tailpct,mean))
        starts.append(datetime.fromisoformat(manifest['started_utc']));ends.append(datetime.fromisoformat(manifest['finished_utc']))
        jobs_out.append(dict(protocol=pid,id=sid,rays_per_block=n,seed=job['base_seed'],mean=mean,error_pct=error,tail_pct=tailpct,
            compute_s=rec['timings']['all_replicates_with_setup_s'],warmup_s=d['warmup_s'],cli_preoutput_s=d['elapsed_before_output_s'],
            timestamp_duration_s=(ends[-1]-starts[-1]).total_seconds()))
    assert len(cells)==expected//10 and len(seedset)==expected*3
    for prev,previous_seeds in screen_seedsets.items():
        overlap=previous_seeds.intersection(seedset)
        if overlap:cross_screen_overlaps.append(dict(first=prev,second=pid,shared_block_seeds=len(overlap),scope='Different molecular input sets; no within-cell repeats or pooled cross-screen RMSE.'))
    allseeds.update(seedset);screen_seedsets[pid]=seedset
    for (sid,n),items in sorted(cells.items()):
        assert len(items)==10
        errors=np.array([i[0] for i in items]);rmse=float(np.sqrt(np.mean(errors**2)));max_tail=max(i[1] for i in items)
        lo,hi=bootstrap(errors,99173+n+sum(map(ord,sid)))
        tab=table[sid,n]
        for v,key in [(rmse,'rmse_pct'),(lo,'rmse_ci_low_pct'),(hi,'rmse_ci_high_pct'),(max_tail,'max_tail_pct')]:close(v,tab[key])
        passed=hi<=2 and max_tail<=.2;assert passed==(tab['pass']=='True')
        row=dict(protocol=pid,id=sid,n=n,rmse_pct=rmse,conditional_ci_low_pct=lo,conditional_ci_high_pct=hi,max_tail_pct=max_tail,passed=passed)
        if sid in refvalues:
            # Additional analysis only: assess whether finite reference uncertainty changes the decision.
            rng=np.random.default_rng(20260919+n+sum(map(ord,sid)))
            means=np.array([i[2] for i in items]);refv=refvalues[sid]
            sampled_ref=refv[rng.integers(0,32,size=(20000,32))].mean(axis=1)
            sample=means[rng.integers(0,10,size=(20000,10))]
            joint=np.sqrt(np.mean((100*(sample/sampled_ref[:,None]-1))**2,axis=1))
            jlo,jhi=np.quantile(joint,[.025,.975]);row.update(joint_ci_low_pct=float(jlo),joint_ci_high_pct=float(jhi),joint_pass=bool(jhi<=2 and max_tail<=.2))
        cells_out.append(row)
    campaign=[r for r in jobs_out if r['protocol']==pid]
    protocol_checks.append(dict(protocol=pid,jobs=len(paths),cells=len(cells),start=min(starts).isoformat(),end=max(ends).isoformat(),
        timestamp_span_s=(max(ends)-min(starts)).total_seconds(),sum_rounded_job_durations_s=sum(r['timestamp_duration_s'] for r in campaign),
        compute_sum_s=sum(r['compute_s'] for r in campaign),warmup_sum_s=sum(r['warmup_s'] for r in campaign),
        preoutput_sum_s=sum(r['cli_preoutput_s'] for r in campaign)))
    print('Verified screen',pid,len(paths),flush=True)
assert not refseeds.intersection(allseeds)

timing=read(LARGE/'timing_manifest.json');timingrows=[];timingseeds=set()
assert len(timing)==25 and len({(r['id'],r['trial']) for r in timing})==25
for m in timing:
    sid=m['id'];d=read(LARGE/'timing_cap4096'/sid/f"trial_{m['trial']:02d}"/'results.json');rec=d['records'][0];runs=rec['runs']
    assert m['returncode']==0 and d['settings']['seed']==m['seed']
    assert rec['input_sha256']==metadata[sid]['xyz_sha256']
    assert d['settings']['rays']==4096 and d['settings']['repeats']==3 and d['settings']['max_collisions']==4096 and d['settings']['threads']==1
    for r in runs:
        assert r['seed'] not in timingseeds;timingseeds.add(r['seed'])
    for a,b in [(m['compute_s'],rec['timings']['all_replicates_with_setup_s']),(m['cli_elapsed_before_output_s'],d['elapsed_before_output_s']),(m['mean_angstrom2'],rec['summary']['ehss_angstrom2']['mean'])]:close(a,b)
    setup=rec['timings']['ehss_setup_s'];trace=sum(r['ehss']['query_s'] for r in runs)
    source=sum(r['impact_source_s'] for r in runs);readout=sum(r['ehss']['readout_s'] for r in runs)
    assert m['process_wall_s']>=d['elapsed_before_output_s']>=d['warmup_s']+m['compute_s']
    timingrows.append(dict(id=sid,trial=m['trial'],wall_s=m['process_wall_s'],compute_s=m['compute_s'],setup_s=setup,
        source_s=source,trace_s=trace,readout_s=readout,warmup_s=d['warmup_s'],preoutput_s=d['elapsed_before_output_s'],
        input_validation_other_s=d['elapsed_before_output_s']-d['warmup_s']-m['compute_s'],
        startup_output_poll_other_s=m['process_wall_s']-d['elapsed_before_output_s'],peak_mib=m['peak_working_set_bytes']/2**20,
        json_bytes=(LARGE/'timing_cap4096'/sid/f"trial_{m['trial']:02d}"/'results.json').stat().st_size))
assert not timingseeds.intersection(allseeds|refseeds)
timing_summary=[]
summary=read(LARGE/'scalability_summary.json')
for sid in metadata:
    rows=[r for r in timingrows if r['id']==sid];assert len(rows)==5
    med={key:statistics.median(r[key] for r in rows) for key in rows[0] if key not in ('id','trial')}
    original=next(r for r in summary['timing'] if r['id']==sid)
    close(med['wall_s'],original['median_process_wall_s'])
    close(max(r['peak_mib'] for r in rows),original['max_peak_working_set_mib'])
    timing_summary.append(dict(id=sid,atoms=metadata[sid]['atoms'],**med,
        compute_share_of_wall_pct=100*med['compute_s']/med['wall_s'],trace_share_of_wall_pct=100*med['trace_s']/med['wall_s']))

writecsv('raw_timing_breakdown.csv',timingrows);writecsv('timing_breakdown_summary.csv',timing_summary)
writecsv('screen_jobs_audited.csv',jobs_out)
write('accuracy_cells_audited.json',cells_out)
result=dict(complete=True,new_trajectory_simulations=0,inventory_verified=len(inventory),
    input_checks=input_checks,reference_checks=reference_checks,protocol_checks=protocol_checks,
    verified_screen_jobs=len(jobs_out),verified_timing_jobs=25,verified_reference_blocks=160,
    all_stated_metrics_and_bootstrap_intervals_reproduced=True,reference_and_timing_seeds_disjoint_from_screens=True,
    cross_screen_seed_overlaps=cross_screen_overlaps,
    large_pass_status_unchanged_with_reference_resampling=all(r['joint_pass']==r['passed'] for r in cells_out if 'joint_pass' in r),
    timing_summary=timing_summary,
    limitations=['No fresh lab-host timing replay; wall clock is checked against stored process manifests and measurement code.',
      'Raw source mmCIF absent from extension ZIP; converted XYZ hashes/counts verified, original conversion not independently replayed.',
      'No new five-assembly independent collision-kernel test.',
      'Input/validation residual and startup/output residual are grouped timer differences, not separately instrumented timings.'])
write('raw_audit_results.json',result)
print(json.dumps(result,indent=2))

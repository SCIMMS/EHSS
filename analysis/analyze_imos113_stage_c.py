from provenance import historical_digest,verify_records
"""Recompute Stage C accuracy and paired whole-process timing from retained rows."""
from pathlib import Path
import argparse,hashlib,json,math,re,statistics
import numpy as np
from analyze_imos113_rmse import error_metrics
from analyze_imos113_readouts import extract
from extend_ehss_panel_calibration import choose
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'output/imos113_stage_c_20260913'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return historical_digest(p)
def key(r):return (r['method'],str(r['arm']),r['id'],r['n'])
def close(a,b):assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12),(a,b)
def timing_stats(v):
    a=np.array(v,float);return dict(repeats=len(a),median_s=float(np.median(a)),q25_s=float(np.quantile(a,.25)),q75_s=float(np.quantile(a,.75)),values_s=a.tolist())
def ratio_stats(imos,own):
    a=np.asarray(imos);b=np.asarray(own);assert len(a)==len(b)==10
    idx=np.random.default_rng(131010).integers(10,size=(20000,10))
    ratios=np.median(a[idx],axis=1)/np.median(b[idx],axis=1)
    return dict(ratio_of_medians=float(np.median(a)/np.median(b)),paired_block_bootstrap_95=np.quantile(ratios,[.025,.975]).tolist())

def main(checkpoint,partial):
    src=BASE/checkpoint;out=src/'results';d=read(src/'design.json');assert (src/'design.json').read_bytes()==(BASE/'design.json').read_bytes()
    for n,h in read(src/'manifest.json').items():
        if (src/n).is_file():assert sha(src/n)==h,n
    refs=read(src/'reference_replicates.json');cells=list(read(src/'initial_calibration.json')['cells'])
    seen_own=set(d['previous_own_scrambles']);seen_imos=set(d['previous_imos_seeds']);used={('own','pooled'):set(),('imos','0'):set(),('imos','1'):set()}
    def checkrow(r):
        assert r['state']=='complete' and r['rays']==3*r['n']
        if r['method']=='imos':
            text=(out/f"{r['label']}.txt").read_text(encoding='utf-8');assert extract(text)==r['omega']
            config=(out/f"{r['label']}.cla").read_text(encoding='utf-8')
            for k,v in dict(seed=r['seed'],Simplify=r['arm'],NrotationsEHSS=3,NgastotalEHSS=r['n'],Repeatseed=1,Numthreads=1).items():
                assert re.findall(r'^'+k+r' (\S+)$',config,re.M)==[str(v)],(r['label'],k)
            assert re.findall(r'Number of Orientations:\s*(\d+)',text)==['3']
            assert re.findall(r'Gas molecules per orientation:\s*(\d+)',text)==[str(r['n'])]
            close(float(re.findall(r'Time taken is a mere\s+([\d.eE+\-]+)\s+seconds',text)[0]),r['total_s'])
        else:
            assert sum(r['bounce_histogram'])==r['rays']
            close(sum(r['weighted_ccs_by_bounce']),r['omega']);close(sum(r[k] for k in ('setup_s','source_s','trace_s','readout_s')),r['total_s'])
            assert sha(src/r['xyz'])==r['input_sha256']
    def newseeds(jobs,paired=False):
        local={}
        for j in jobs:
            if j['method']=='own':
                for b in range(3):
                    seed=j['seed']+10007*b;assert seed not in seen_own;seen_own.add(seed)
            else:
                seed=j['seed'];ident=(j['id'],j['n'],j['rep'])
                if paired and seed in local:assert local[seed]==ident
                else:assert seed not in seen_imos;seen_imos.add(seed);local[seed]=ident
    calibration_runs=0
    for wave in range(1,7):
        requests=read(out/f'wave_{wave}_requests.json');expected=[]
        for (method,arm),bridges in used.items():
            for (name,n),reasons in choose([c for c in cells if (c['method'],str(c['arm']))==(method,arm)],bridges).items():
                expected.append(dict(id=name,n=n,method=method,arm='pooled' if method=='own' else int(arm),reasons=reasons))
        assert requests==expected
        if not requests:break
        jobs=read(out/f'wave_{wave}_jobs.json');newseeds(jobs,True);rows=[]
        for method in ('own','imos'):
            p=out/f'cal_w{wave}_{method}.rows.json'
            if p.exists():rows+=read(p)
        assert len(rows)==len(jobs)==8*len(requests);lookup={r['label']:r for r in rows}
        for j in jobs:
            r=lookup[j['label']];assert all(r[k]==v for k,v in j.items());checkrow(r)
        summary=read(out/f'wave_{wave}_summary.json');assert summary['complete']
        for req in requests:
            g=sorted([r for r in rows if key(r)==key(req)],key=lambda r:r['rep']);assert len(g)==8
            actual=next(c for c in summary['cells'] if key(c)==key(req))
            m=error_metrics([r['omega'] for r in g],statistics.mean(refs[req['id']]),refs[req['id']])
            for k in ('rmse_pct','bias_pct','mean'):close(actual[k],m[k])
            np.testing.assert_allclose(actual['rmse_95_bootstrap_pct'],m['rmse_95_bootstrap_pct'],rtol=1e-12)
            close(actual['median_s'],statistics.median(r['total_s'] for r in g))
            for reason in req['reasons']:
                if reason['kind']=='one_geometric_midpoint':used[(req['method'],str(req['arm']))].add((req['id'],reason['target_rmse_pct']))
        cells+=summary['cells'];calibration_runs+=len(rows)
    else:raise AssertionError('Finite search not complete')
    locked=read(out/'frozen_selection.json');locked_hash=sha(out/'frozen_selection.json')
    assert locked['calibration_cells']==cells and locked['initial_calibration_sha256']==sha(src/'initial_calibration.json')
    assert locked['runner_sha256']==sha(src/'run_imos113_stage_c.py')
    for s in locked['selections']:
        eligible=[r for r in cells if (r['id'],r['method'])==(s['id'],s['method']) and r['rmse_95_bootstrap_pct'][1]<=s['target_rmse_pct'] and r['tail_bound_pct']<=s['target_rmse_pct']/10]
        expected=min(eligible,key=lambda r:(r['median_s'],r['n'],str(r['arm']))) if eligible else None
        assert expected==s['selected']
    fd=read(out/'final_design.json');assert fd['selection_sha256']==locked_hash;newseeds(fd['jobs'])
    final=[r for method in ('own','imos') for r in read(out/f'final_{method}.rows.json')]
    assert len(final)==len(fd['jobs']);lookup={r['label']:r for r in final}
    for j in fd['jobs']:
        r=lookup[j['label']];assert all(r[k]==v for k,v in j.items());checkrow(r)
    accuracy=read(out/'final_accuracy_summary.json');assert accuracy['complete'] and accuracy['selection_sha256']==locked_hash
    assert len(accuracy['outcomes'])==len(locked['selections'])==8
    for a,s in zip(accuracy['outcomes'],locked['selections']):assert all(a[k]==v for k,v in s.items())
    for outcome in accuracy['outcomes']:
        if outcome['selected'] is None:assert outcome['state']=='no_calibration_candidate';continue
        g=sorted([r for r in final if key(r)==key(outcome['selected'])],key=lambda r:r['rep'])
        assert len(g)==20 and [r['rep'] for r in g]==list(range(20))
        ref=statistics.mean(refs[outcome['id']]);m=error_metrics([r['omega'] for r in g],ref,refs[outcome['id']])
        for k in ('rmse_pct','bias_pct','mean'):close(m[k],outcome['metrics'][k])
        np.testing.assert_allclose(m['rmse_95_bootstrap_pct'],outcome['metrics']['rmse_95_bootstrap_pct'],rtol=1e-12)
        tail=max(r.get('tail_bound',0) for r in g)/ref*100;target=outcome['target_rmse_pct'];lo,hi=m['rmse_95_bootstrap_pct']
        state='pass' if hi<=target and tail<=target/10 else ('fail' if lo>target or tail>target/10 else 'uncertain')
        assert state==outcome['state'];close(tail,outcome['max_sampled_tail_pct'])
    blocks=read(out/'timing_blocks.json') if (out/'timing_blocks.json').exists() else []
    assert [b['block'] for b in blocks]==list(range(len(blocks)))
    if not partial:
        done=read(out/'complete.json');assert done['complete'] and done['final_settings_unchanged'] and done['selection_sha256']==locked_hash
        assert done['final_runs']==len(final) and done['timing_blocks']==len(blocks)==10
    processes={r['label']:r for r in read(out/'processes.json')};comparisons=[];worker_versions=set()
    for r in processes.values():
        assert r['exitcode']==0 and (out/f"{r['label']}.stderr.txt").stat().st_size==0
        if 'own_code_cache_files_before' in r:
            payload=read(out/f"{r['label']}.json");spec=src/f"{r['label']}.spec.json"
            assert payload['complete'] and payload['source_spec_sha256']==sha(spec)
            assert payload['requested_threads']==1
            worker_versions.add(tuple(payload[k] for k in ('python','numpy','scipy','numba')))
            measured=payload['import_s']+payload['warmup_s']+sum(v['input_s']+v['total_s'] for v in payload['rows'])
            assert measured<=payload['python_elapsed_before_output_s']+1e-6
            assert payload['python_elapsed_before_output_s']<=r['wall_s']+1e-6
    assert len(worker_versions)==1
    for block in blocks:
        assert set(block['methods'])=={'imos_t100','own_t100','imos_t050','own_t050'}
        plan=read(out/f"timing_block_{block['block']}.jobs.json");assert plan['selection_sha256']==locked_hash;newseeds(plan['jobs'])
        planned={j['label']:j for j in plan['jobs']}
        for arm in block['methods'].values():
            assert set(arm['workload'])=={'1CRN','1LYZ'} and len(arm['workload'])==2
            assert arm['paired_outputs_exact'];assert arm['batch_call']==processes[arm['batch_call']['label']]
            assert len(arm['single_rows'])==len(arm['batch_rows'])==len(arm['single_calls'])==2
            for a,b,call in zip(arm['single_rows'],arm['batch_rows'],arm['single_calls']):
                assert key(a)==key(b) and a['seed']==b['seed'] and a['omega']==b['omega']
                if a['method']=='own':
                    for k in ('pa','cap','unresolved','tail_bound','bounce_histogram','weighted_ccs_by_bounce'):assert a[k]==b[k]
                for r in (a,b):
                    j=planned[r['label'].rsplit('_',1)[0]];assert all(r[k]==v for k,v in j.items() if k!='label');checkrow(r)
                assert call==processes[call['label']]
            close(sum(c['wall_s'] for c in arm['single_calls']),arm['sum_single_wall_s']);close(arm['batch_call']['wall_s'],arm['batch_wall_s'])
    if len(blocks)==10:
        for target in (1.,.5):
            tag=f't{int(target*100):03d}'
            for scope,name in [('batch','two_molecule_workload'),('single','1CRN'),('single','1LYZ')]:
                values={}
                for method in ('imos','own'):
                    values[method]=[]
                    for block in blocks:
                        arm=block['methods'][method+'_'+tag]
                        value=arm['batch_wall_s'] if scope=='batch' else next(call['wall_s'] for r,call in zip(arm['single_rows'],arm['single_calls']) if r['id']==name)
                        values[method].append(value)
                names=['1CRN','1LYZ'] if scope=='batch' else [name]
                matched=[r for r in accuracy['outcomes'] if r['id'] in names and r['target_rmse_pct']==target]
                assert len(matched)==2*len(names)
                eligible=all(r['state']=='pass' for r in matched)
                comparisons.append(dict(scope=scope,id=name,target_rmse_pct=target,equal_error_claim_eligible=eligible,
                    imos=timing_stats(values['imos']),own=timing_stats(values['own']),**ratio_stats(values['imos'],values['own'])))
    result=dict(complete=len(blocks)==10 and (out/'complete.json').exists(),checkpoint=checkpoint,
        calibration_additional_runs=calibration_runs,final_runs=len(final),accuracy=accuracy['outcomes'],timing_blocks=len(blocks),timing=comparisons,
        selection_sha256=locked_hash,final_design_sha256=sha(out/'final_design.json'),environment=read(out/'environment.json'),
        own_worker_versions=dict(zip(('python','numpy','scipy','numba'),next(iter(worker_versions)))),
        caveats=['Run/reference percentile bootstrap is an estimate, not a guarantee.',
            'Whole-process timing uses existing code caches, includes import/runtime/input/output and fresh geometry; not an OS cold-cache measurement.',
            'Internal-timer calibration selection is finite and is not proven optimal for process latency.',
            'An equal-error ratio is eligible only when both frozen final configurations pass the target.',
            'Batch is the same two input requests at one target; synthetic rotations and timing replays are not final accuracy samples.'])
    path=BASE/('stage_c_summary.json' if result['complete'] else 'stage_c_accuracy_checkpoint_summary.json')
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(complete=result['complete'],calibration_runs=calibration_runs,final_runs=len(final),timing_blocks=len(blocks),
        accuracy=[dict(id=r['id'],method=r['method'],target=r['target_rmse_pct'],state=r['state'],rmse=r.get('metrics',{}).get('rmse_pct')) for r in accuracy['outcomes']],timing=comparisons),indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',default='returned');ap.add_argument('--allow-partial',action='store_true');args=ap.parse_args();main(args.checkpoint,args.allow_partial)

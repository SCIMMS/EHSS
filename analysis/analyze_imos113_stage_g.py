from provenance import historical_digest,verify_records
"""Audit all final Stage G records and estimate within-host paired timing ratios."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib,itertools,json,math,re,zipfile
import numpy as np
from run_imos113_stage_g import validate_design, final_summary
from run_imos113_stage_f_recovery import parse_result
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/imos113_stage_g_20260914'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return historical_digest(p)
def close(a,b):assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(a,b)

def ratio_stats(imos,own):
    a=np.array(imos);b=np.array(own);assert len(a)==len(b)==5 and np.all(a>0) and np.all(b>0)
    # Enumerate every paired five-block bootstrap sample exactly (5**5=3125).
    ix=np.array(list(itertools.product(range(5),repeat=5)))
    boot=np.median(a[ix],axis=1)/np.median(b[ix],axis=1)
    return dict(ratio_of_medians=float(np.median(a)/np.median(b)),
        paired_block_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
        imos_median_s=float(np.median(a)),own_median_s=float(np.median(b)),
        imos_values_s=a.tolist(),own_values_s=b.tolist(),blocks=5)

def main():
    src=BASE/'returned';out=src/'results'
    verify_records(ROOT)
    for name in ('manifest.json','design.json','frozen_selection.json'):assert sha(src/name)==sha(BASE/name)
    omitted=[];verified=0
    for n,h in read(src/'manifest.json').items():
        if (src/n).is_file():assert sha(src/n)==h,n;verified+=1
        else:omitted.append(n);assert historical_digest(src/n)==h,n
    assert sum(n.startswith('src/') for n in omitted)==175
    d=read(src/'design.json');s=read(src/'frozen_selection.json');validate_design(d,s)
    assert sha(src/'frozen_selection.json')==d['selection_sha256']
    parent_paths={'stage_d_v1':ROOT/'output/imos113_stage_d_20260913/returned',
                  'stage_e_recovery_v1':ROOT/'output/imos113_stage_e_20260913/returned',
                  'stage_f_recovery_v1':ROOT/'output/imos113_stage_f_recovery_20260913/returned'}
    for folder,hashes in d['remote_parents'].items():
        for n,h in hashes.items():assert sha(parent_paths[folder]/n)==h,(folder,n)
    for n,h in s['calibration_sources'].items():assert sha(ROOT/n)==h,n
    env=read(out/'environment.json');assert env['threads']==1 and env['exe_sha256']==d['exe_sha256']
    assert env['vdw_sha256']==read(src/'inventory.json')['tables']['vdwimos.xlsx']['sha256']
    for name,info in read(out/'input_audit.json').items():
        npz=src/'inputs'/f'{name}.npz';mfj=out/f'{name}.mfj'
        assert sha(npz)==info['npz_sha256'] and sha(mfj)==info['mfj_sha256']
        np.testing.assert_array_equal(np.loadtxt(mfj,skiprows=6,ndmin=2)[:,:3],np.load(npz)['centers'])
    final=read(out/'final_rows.json');timing=read(out/'timing_records.json');warm=read(out/'warmup_rows.json')
    calls=read(out/'processes.json');done=read(out/'complete.json');status=read(src/'status.json')
    assert status['state']=='complete' and done['complete'] and not (src/'error.txt').exists()
    assert len(final)==done['final_runs']==720 and len(timing)==190 and len(warm)==1
    assert done['timing_replayed_runs']==360 and done['warmup_runs']==1 and len(calls)==done['processes']==281
    assert done['timing_blocks']==5 and done['selection_sha256']==d['selection_sha256']
    assert done['additional_calibration']==done['automatic_followup']==0
    assert done['process_anomalies']==[]
    byprocess={c['label']:c for c in calls};assert len(byprocess)==281
    allrows=final+warm+[r for record in timing for r in record['rows']]
    lookup={r['label']:r for r in allrows};assert len(allrows)==len(lookup)==1081
    versions=set();physical_checks=0
    for call,p in zip(calls,d['process_plan']):
        label=p['label'];assert call['label']==label and call['phase']==p['phase'] and call['method']==p['method']
        assert call['state']=='exited' and call['exitcode']==0 and call['eligible_for_normal_process_timing'] and call['outputs_verified_complete']
        assert call['wall_s']>0 and call['timeout_s']<=p['timeout_s']
        assert not (out/f'{label}.stderr.txt').read_bytes()
        if p['method']=='imos':
            assert read(out/f'{label}.jobs.json')==p['jobs']
            stdout=(out/f'{label}.stdout.txt').read_text(encoding='utf-8')
            if len(p['jobs'])>1:assert len(re.findall(r'Finnished running cla file number \d+',stdout))==len(p['jobs'])
            else:assert 'Time taken is a mere' in stdout
        else:
            payload=read(out/f'{label}.json');spec=read(src/f'{label}.spec.json')
            assert payload['complete'] and payload['requested_threads']==1
            assert payload['source_spec_sha256']==sha(src/f'{label}.spec.json')
            assert spec['source_hashes']==d['source_hashes'] and len(payload['rows'])==len(p['jobs'])
            versions.add(tuple(payload[k] for k in ('python','numpy','scipy','numba')))
            measured=payload['import_s']+payload['warmup_s']+sum(r['input_s']+r['total_s'] for r in payload['rows'])
            assert measured<=payload['python_elapsed_before_output_s']+1e-6<=call['wall_s']+1e-5
            if p['phase']=='timing':assert call['own_code_cache_files_before']>0
        for ji,j in enumerate(p['jobs']):
            r=lookup[j['label']];assert all(r[k]==v for k,v in j.items()) and r['state']=='complete'
            assert r['process_label']==label and r['rays']==3*j['n'] and math.isfinite(r['omega'])
            if p['method']=='imos':
                parsed=parse_result(out/f"{j['label']}.txt",j);assert all(r[k]==v for k,v in parsed.items())
                cfg=(out/f"{j['label']}.cla").read_text(encoding='ascii')
                for k,v in dict(seed=j['seed'],Simplify=j['arm'],Numthreads=1,Repeatseed=1,NgastotalEHSS=j['n'],NrotationsEHSS=3,HandB=0,DragRG=0,PA=0,TM=0,Accommodation=0,Acommodation=0).items():
                    assert re.findall(r'^'+k+r' (\S+)$',cfg,re.M)==[str(v)],(label,k)
                assert re.findall(r'^EHSS/DHSS (\S+)$',cfg,re.M)==['1']
            else:
                rr=payload['rows'][ji];assert all(r[k]==v for k,v in rr.items())
                assert all(spec['jobs'][ji][k]==v for k,v in j.items())
                assert sha(src/r['xyz'])==r['input_sha256']
                assert sum(r['bounce_histogram'])==r['rays']
                close(sum(r['weighted_ccs_by_bounce']),r['omega'])
                close(sum(r[k] for k in ('setup_s','source_s','trace_s','readout_s')),r['total_s'])
                physical_checks+=1
    assert len(versions)==1 and physical_checks==541
    expected_final=[j for p in d['process_plan'] if p['phase']=='final' for j in p['jobs']]
    assert [r['label'] for r in final]==[j['label'] for j in expected_final]
    refs=read(src/'reference_replicates.json');accuracy=final_summary(final,s,refs)
    assert accuracy==read(out/'final_accuracy_summary.json')
    for o in accuracy['outcomes']:
        g=np.array([r['omega'] for r in final if r['id']==o['id'] and r['method']==o['method']]);ref=np.mean(refs[o['id']])
        errors=100*(g-ref)/ref;close(float(np.sqrt(np.mean(errors**2))),o['metrics']['rmse_pct'])
        close(o['metrics']['rmse_pct']**2,o['metrics']['bias_pct']**2+o['metrics']['sd_pct']**2*19/20)
    for block in range(5):
        for method in ('imos','own'):
            group=[t for t in timing if t['block']==block and t['method']==method]
            singles={r['id']:r for t in group if t['mode']=='single' for r in t['rows']}
            batches={r['id']:r for t in group if t['mode']=='batch' for r in t['rows']}
            assert set(singles)==set(batches)==set(d['panel_ids'])
            for t in group:assert t['call']==byprocess[t['label']]
            for name in d['panel_ids']:
                a,b=singles[name],batches[name]
                for k in ['omega','seed','n','arm']+(['pa','cap','unresolved','tail_bound','bounce_histogram','weighted_ccs_by_bounce'] if method=='own' else []):assert a[k]==b[k]
    comparisons=[]
    for name in d['panel_ids']+['all_18_batch']:
        values={}
        for method in ('imos','own'):
            values[method]=[]
            for block in range(5):
                hits=[t for t in timing if t['block']==block and t['method']==method and (t['mode']=='batch' if name=='all_18_batch' else t['mode']=='single' and t['rows'][0]['id']==name)]
                assert len(hits)==1;values[method].append(hits[0]['call']['wall_s'])
        qualified=name in accuracy['both_methods_pass'] if name!='all_18_batch' else len(accuracy['both_methods_pass'])==18
        comparisons.append(dict(id=name,scope='batch' if name=='all_18_batch' else 'single',target_qualified=qualified,
                                **ratio_stats(values['imos'],values['own'])))
    counts={m:dict(Counter(o['state'] for o in accuracy['outcomes'] if o['method']==m)) for m in ('imos','own')}
    result=dict(complete=True,status=status,original_archive_sha256=read(BASE/'final_archive_pointer.json')['sha256'],
        accuracy_runs=720,timing_replayed_runs=360,excluded_warmup_runs=1,processes=281,
        missing_rows=0,duplicate_rows=0,process_anomalies=[],paired_single_batch_exact=True,
        accuracy_counts=counts,accuracy=accuracy,timing=comparisons,environment=env,
        own_versions=dict(zip(('python','numpy','scipy','numba'),next(iter(versions)))),
        elapsed_from_first_final_s=(datetime.fromisoformat(status['time'])-datetime.fromisoformat(read(BASE/'remote_launch_observation.json')['time_kst'])).total_seconds(),
        manifest_present_verified=verified,historical_source_hash_entries_consistent=175,
        selection_sha256=d['selection_sha256'],
        timing_statistic='Ratio of method medians; exact enumeration of 3125 paired five-block bootstrap resamples for percentile 95% interval. Five blocks give limited uncertainty resolution; no simultaneous guarantee.',
        caveats=['A practical 2% target chosen after the earlier study; independent new seeds, earlier results unchanged.',
            'Target-qualified speed comparisons use only both-pass structures; all other outcomes remain visible.',
            'All-18 batch includes three structures with at least one uncertain outcome and is a workload latency comparison, not an all-18 qualified 2% speedup.',
            'One lab PC, requested thread 1, existing code cache, Popen-to-exit including runtime and fresh geometry; no OS cold-cache claim.',
            'Calibration internal timing selected candidates; no claim of global minimum process cost or all-method superiority.',
            'Original source bytes are not redistributed or revalidated here; historical hash labels are checked only for consistency.'],
        provenance={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),src/'design.json',src/'frozen_selection.json',out/'final_rows.json',out/'timing_records.json',out/'processes.json']})
    (BASE/'stage_g_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(complete=True,accuracy_counts=counts,both_pass=accuracy['both_methods_pass'],timing=comparisons),indent=2))

if __name__=='__main__':main()

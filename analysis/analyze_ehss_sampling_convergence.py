from provenance import historical_digest,verify_records
"""Post-process archived estimates only. No tracing, vendor runs or new accuracy seeds."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/ehss_sampling_convergence_20260913'
B=20000
HASHES={}

def read(name):
    p=ROOT/name
    HASHES[str(p.relative_to(ROOT)).replace('\\','/')]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text(encoding='utf-8'))

def save(name,x):
    (OUT/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def ci(x):return np.quantile(x,[.025,.975]).tolist()

def main():
    OUT.mkdir(exist_ok=True)
    records=[];refs={};checks=[]
    def reference(name):
        key='development:'+name
        if key not in refs:
            r=read(f'output/ehss_scaling_local_20260913/results/campaign/{name}.json')['reference']
            refs[key]=dict(values=[x['omega'] for x in r],max_sampled_tail=max(x['tail_bound'] for x in r))
        return key
    # Use one traversal only as independent observations; bridge replaces rather than adds rays.
    native=read('output/ehss_native_ablation_20260913/rows.json')
    bridge=read('output/ehss_native_ablation_20260913/cap4096_bridge/rows.json')
    ns=read('output/ehss_native_ablation_20260913/summary.json')
    bs=read('output/ehss_native_ablation_20260913/cap4096_bridge/summary.json')
    assert HASHES['output/ehss_native_ablation_20260913/rows.json']==ns['raw_sha256']
    assert HASHES['output/ehss_native_ablation_20260913/cap4096_bridge/rows.json']==bs['rows_sha256']
    assert len(native)==768 and len(bridge)==384
    for rows in (native,bridge):
        pairs=defaultdict(list)
        for r in rows:pairs[(r['id'],r['sampler'],r['power'],r['rep'])].append(r)
        for pair in pairs.values():
            assert len(pair)==2 and {r['mode'] for r in pair}=={'flat','bvh'}
            for field in ('omega','pa','tail_bound','unresolved','max_bounces','hit_fraction'):
                assert pair[0][field]==pair[1][field]
    primary=[r for r in native if r['id'] in ('1CRN','1BNA','1LYZ')]+bridge
    for r in primary:
        if r['mode']!='bvh':continue
        assert r['unresolved']==0
        records.append(dict(cohort='native',id=r['id'],method=r['sampler'],rays=2**r['power'],
            rep=r['rep'],seed=r['seed'],omega=r['omega'],reference=reference(r['id']),
            tail=r['tail_bound'],cap=64 if r['id'] in ('1CRN','1BNA','1LYZ') else 4096))
    assert len(records)==384
    # Stage A: initial prespecified grid only. Exclude readout diagnostics and the analytic sphere.
    ar=read('output/imos113_stage_a_20260913/returned/results/rows.json')
    asum=read('output/imos113_stage_a_20260913/stage_a_summary.json')
    assert HASHES['output/imos113_stage_a_20260913/returned/results/rows.json']==asum['rows_sha256']
    for r in ar:
        if r['stage']!='simplify_calibration' or r['id']=='sphere':continue
        assert r['state']=='complete' and r['imos']['exitcode']==0 and r['handb']==r['dragrg']==0
        assert r['total_rays']==r['own']['rays']==3*r['n']
        key=reference(r['id'])
        for method,val,seed in [('imos_s'+str(r['simplify']),float(r['imos']['ccs_values'][0]),r['seed']),
                                ('own_sobol',r['own']['omega'],r['own_seed'])]:
            records.append(dict(cohort='stage_a',id=r['id'],method=method,rays=r['total_rays'],
                rep=r['rep'],seed=seed,omega=val,reference=key,tail=None if method.startswith('imos') else r['own']['tail_bound']))
    # Panel: all initial own grid points; vendor D and E including the four downward cells.
    panelrefs=read('output/imos113_stage_d_20260913/returned/reference_replicates.json')
    assert panelrefs==read('output/imos113_stage_e_20260913/returned/reference_replicates.json')
    for name,values in panelrefs.items():refs['panel:'+name]=dict(values=values,max_sampled_tail=None)
    own=read('output/ehss_publication_panel_20260913/own_calibration_v1/rows.json')
    osum=read('output/ehss_publication_panel_20260913/own_calibration_v1/summary.json')
    assert HASHES['output/ehss_publication_panel_20260913/own_calibration_v1/rows.json']==osum['raw_sha256']
    assert len(own)==432
    for r in own:
        assert r['state']=='complete'
        records.append(dict(cohort='panel',id=r['id'],method='own_sobol',rays=r['rays'],rep=r['rep'],seed=r['seed'],
            omega=r['omega'],reference='panel:'+r['id'],tail=r['tail_bound'],stage='own_initial'))
    for stage,count in [('d',280),('e',312)]:
        base=f'output/imos113_stage_{stage}_20260913/returned'
        rows=read(base+'/results/calibration_rows.json');d=read(base+'/design.json')
        assert read(base+'/status.json')['state']=='complete' and len(rows)==count
        expected=[j for cell in d['cells'] for j in cell['jobs']]
        assert len(expected)==len(rows)
        for r,j in zip(rows,expected):
            assert all(r[k]==v for k,v in j.items()) and r['rays']==3*r['n'] and r['state']=='complete'
            records.append(dict(cohort='panel',id=r['id'],method='imos_s'+str(r['arm']),rays=r['rays'],rep=r['rep'],
                seed=r['seed'],omega=r['omega'],reference='panel:'+r['id'],tail=None,stage=stage))
    fdesign=read('output/imos113_stage_f_20260913/design.json')
    for name,h in fdesign['source_hashes'].items():assert historical_digest(ROOT/name)==h,name
    checks+=['576 archived flat/BVH pairs match physical fields; only 384 primary BVH rows enter native statistics.',
             'Large-case cap4096 replaces cap64; no replay is counted as a new replicate.',
             'Stage A readout diagnostics and sphere excluded; own 16 distinct estimates and vendor 8 per arm/budget.',
             'Vendor D/E 592 rows match frozen jobs and both cohorts are complete; own initial grid has 432 rows.',
             'Historical numerical source hash labels are consistent; removed source bytes are not revalidated; no numerical experiment invoked.']
    rng=np.random.default_rng(2026091307)
    refdraw={k:np.asarray(v['values'])[rng.integers(len(v['values']),size=(B,len(v['values'])))].mean(axis=1) for k,v in refs.items()}
    groups=defaultdict(list)
    for r in records:groups[(r['cohort'],r['id'],r['method'],r['rays'])].append(r)
    cells=[];draws={};indices={}
    for key,group in sorted(groups.items()):
        cohort,name,method,n=key;group=sorted(group,key=lambda x:x['seed']);m=len(group)
        assert m==(16 if cohort=='stage_a' and method=='own_sobol' else 8)
        assert len({r['seed'] for r in group})==m
        a=np.array([r['omega'] for r in group]);rk=group[0]['reference'];rr=np.asarray(refs[rk]['values']);ref=rr.mean()
        e=100*(a-ref)/ref;bias=e.mean();var=e.var();rmse=np.sqrt(np.mean(e**2))
        assert math.isclose(rmse**2,bias**2+var,rel_tol=1e-12,abs_tol=1e-18)
        # Preserve matched vendor Simplify seed pairing in bootstrap draws, never pool arms as independent.
        ik=(cohort,name,'imos' if method.startswith('imos') else method,n)
        if ik not in indices:indices[ik]=rng.integers(m,size=(B,m))
        v=a[indices[ik]];rb=refdraw[rk];eb=100*(v-rb[:,None])/rb[:,None]
        mb=np.sqrt(np.mean(eb**2,axis=1));sb=np.std(eb,axis=1,ddof=1)
        sd=np.std(e,ddof=1)
        c=dict(cohort=cohort,id=name,method=method,rays=n,repeats=m,reference=ref,rmse_pct=float(rmse),
            bias_pct=float(bias),sd_pct=float(sd),population_variance_pct2=float(var),
            variance_fraction=float(var/rmse**2),squared_bias_fraction=float(bias**2/rmse**2),
            rmse_ci=ci(mb),bias_ci=ci(eb.mean(axis=1)),sd_ci=ci(sb),
            reference_se_pct=float(rr.std(ddof=1)/np.sqrt(len(rr))/ref*100),
            max_sampled_tail_pct=None if group[0]['tail'] is None else max(r['tail'] for r in group)/ref*100)
        # Independent metric check against archived summaries.
        if cohort=='native':
            pool=ns['cells'] if name in ('1CRN','1BNA','1LYZ') else bs['cells']
            old=next(x for x in pool if x['id']==name and x['sampler']==method and x['mode']=='bvh' and x['rays']==n)
        elif cohort=='stage_a':
            old=next(x for x in asum['summary'] if x['id']==name and x['rays']==n and x['method']==('own' if method=='own_sobol' else 'imos') and str(x['arm'])==('pooled' if method=='own_sobol' else method[-1]))
        elif method=='own_sobol':old=next(x for x in osum['summary'] if x['id']==name and x['rays']==n)
        else:old=None
        if old:
            for field in ('rmse_pct','bias_pct','sd_pct'):assert math.isclose(c[field],old[field],rel_tol=1e-10,abs_tol=1e-10),(key,field)
        cells.append(c);draws[key]=dict(rmse=mb,sd=sb)
    slopes=[];slope_draws={}
    curves=defaultdict(list)
    for c in cells:curves[(c['cohort'],c['id'],c['method'])].append(c)
    for key,curve in sorted(curves.items()):
        curve=sorted(curve,key=lambda c:c['rays'])
        # Use common vendor D->E upward interval for every arm; downward cells remain in cell tables.
        if key[0]=='panel' and key[2].startswith('imos'):curve=[c for c in curve if c['rays'] in (24576,98304)]
        x=np.log([c['rays'] for c in curve]);w=(x-x.mean())/sum((x-x.mean())**2)
        s=dict(cohort=key[0],id=key[1],method=key[2],points=len(curve),rays=[c['rays'] for c in curve])
        for metric in ('rmse','sd'):
            y=np.log([c[metric+'_pct'] for c in curve]);alpha=-float(w@y)
            bd=np.stack([draws[(c['cohort'],c['id'],c['method'],c['rays'])][metric] for c in curve])
            ab=-w@np.log(np.maximum(bd,1e-300))
            s[metric+'_alpha']=alpha;s[metric+'_alpha_ci']=ci(ab)
            if len(curve)>2:
                loo=[]
                for omitted in range(len(curve)):
                    keep=np.arange(len(curve))!=omitted;xx=x[keep];yy=y[keep]
                    loo.append(-float((xx-xx.mean())@yy/sum((xx-xx.mean())**2)))
                s[metric+'_leave_one_budget_out_range']=[min(loo),max(loo)]
            slope_draws[(key,metric)]=ab
        slopes.append(s)
    ratios=[]
    for cohort,names in [('native',sorted({c['id'] for c in cells if c['cohort']=='native'})),('stage_a',['1CRN','1LYZ'])]:
        for name in names:
            methods=['iid'] if cohort=='native' else ['imos_s0','imos_s1']
            baseline='sobol' if cohort=='native' else 'own_sobol'
            nsamp=sorted({c['rays'] for c in cells if c['cohort']==cohort and c['id']==name})
            for method in methods:
                for n in nsamp:
                    ca=next(c for c in cells if (c['cohort'],c['id'],c['method'],c['rays'])==(cohort,name,method,n))
                    cb=next(c for c in cells if (c['cohort'],c['id'],c['method'],c['rays'])==(cohort,name,baseline,n))
                    a=draws[(cohort,name,method,n)];b=draws[(cohort,name,baseline,n)]
                    ratios.append(dict(cohort=cohort,id=name,numerator=method,denominator=baseline,rays=n,
                        rmse_ratio=ca['rmse_pct']/cb['rmse_pct'],rmse_ratio_ci=ci(a['rmse']/b['rmse']),
                        sd_ratio=ca['sd_pct']/cb['sd_pct'],sd_ratio_ci=ci(a['sd']/b['sd'])))
    delta=[]
    for name in sorted({s['id'] for s in slopes if s['cohort']=='native'}):
        a=next(s for s in slopes if (s['cohort'],s['id'],s['method'])==('native',name,'sobol'))
        b=next(s for s in slopes if (s['cohort'],s['id'],s['method'])==('native',name,'iid'))
        delta.append(dict(id=name,alpha_sobol_minus_iid=a['rmse_alpha']-b['rmse_alpha'],ci=ci(slope_draws[(('native',name,'sobol'),'rmse')]-slope_draws[(('native',name,'iid'),'rmse')])))
    data=dict(complete=True,analysis_only=True,bootstrap_draws=B,bootstrap_seed=2026091307,
        scope='Archived native primary grid, Stage A molecular calibration, initial own18 grid and IMoS D/E. Stage F not returned/included. No holdout or adaptive own extensions pooled.',
        cells=cells,slopes=slopes,ratios=ratios,native_alpha_differences=delta,
        checks=checks,references=refs,
        caveats=['Pointwise percentile bootstrap, not simultaneous intervals; empirical finite-grid slopes are not asymptotic convergence orders.',
                 'Bias is sample mean discrepancy, not proof of persistent algorithmic bias. MSE uses population variance; reported SD uses ddof=1.',
                 'Panel vendor two-point slopes are especially noisy and subsequent budget was adaptive; no cross-method matched-N or speed ratio on this panel.',
                 'Reference resampling captures run uncertainty, not unknown systematic model/kernel error or unseen path tails.',
                 'Calibration seed replicates only; no change to original final selections. Same vendor seed does not guarantee identical rays.'])
    save('analysis.json',data);save('source_observations.json',records)
    save('provenance.json',dict(files=HASHES,historical_source_hash_entries_consistent=175,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_simulations=0))
    print(json.dumps(dict(native_slopes=[s for s in slopes if s['cohort']=='native'],native_high_ratios=[r for r in ratios if r['cohort']=='native' and r['rays']==16384],stage_a_slopes=[s for s in slopes if s['cohort']=='stage_a'],stage_a_high=[c for c in cells if c['cohort']=='stage_a' and c['rays']==196608]),indent=2))



if __name__=='__main__':main()

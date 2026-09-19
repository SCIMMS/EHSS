from provenance import historical_digest,verify_records
"""Report all final own-panel target outcomes, including uncertainty and failure."""
from pathlib import Path
import json,hashlib,statistics,math
from analyze_imos113_rmse import error_metrics
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'output/ehss_publication_panel_20260913';OUT=BASE/'own_holdout_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return historical_digest(p)

def main():
    design=read(OUT/'design.json');rows=read(OUT/'rows.json');complete=read(OUT/'complete.json')
    assert complete['terminal'] and len(rows)==complete['runs']==design['planned_runs']==700
    assert sha(BASE/'own_selection_v1.json')==design['selection_sha256']
    assert sha(ROOT/'scripts/run_ehss_panel_own_holdout.py')==design['runner_sha256']
    assert sha(ROOT/'scripts/calibrate_ehss_publication_panel.py')==design['core_runner_sha256']
    for n,h in design['source_hashes'].items():assert sha(ROOT/n)==h
    for row,job in zip(rows,design['jobs']):
        assert all(row[k]==v for k,v in job.items())
        if row['state']=='complete':
            assert row['rays']==3*row['n']==sum(row['bounce_histogram'])
            assert math.isclose(sum(row['weighted_ccs_by_bounce']),row['omega'],rel_tol=1e-10)
            assert math.isclose(row['total_s'],sum(row[k] for k in ('setup_s','source_s','trace_s','readout_s')))
    metrics={};outcomes=[]
    selection=read(BASE/'own_selection_v1.json')
    for item in selection['selections']:
        chosen=item['selected'];name=item['id'];target=item['target_rmse_pct']
        if chosen is None:
            outcomes.append(dict(id=name,target_rmse_pct=target,state='no_calibration_candidate'));continue
        n=chosen['n'];key=(name,n)
        if key not in metrics:
            group=sorted([r for r in rows if r['id']==name and r['n']==n],key=lambda r:r['rep'])
            assert [r['rep'] for r in group]==list(range(20))
            failed=[r for r in group if r['state']!='complete']
            if failed:
                metrics[key]=dict(id=name,n=n,rays=3*n,state='execution_failure',failed_runs=len(failed))
                outcomes.append(dict(id=name,atoms=item['atoms'],target_rmse_pct=target,
                    state='execution_failure',metrics=metrics[key],calibration_rmse_pct=chosen['rmse_pct']))
                continue
            refs=[r['omega'] for r in read(BASE/'references_v1'/f'{name}.json')['reference']];ref=statistics.mean(refs)
            m=error_metrics([r['omega'] for r in group],ref,refs,seed=9831)
            m.update(id=name,n=n,rays=3*n,state='measured',reference=ref,
                median_s=statistics.median(r['total_s'] for r in group),
                component_medians_s={k:statistics.median(r[k] for r in group) for k in ('setup_s','source_s','trace_s','readout_s')},
                max_tail_pct=max(r['tail_bound'] for r in group)/ref*100,
                unresolved_total=sum(r['unresolved'] for r in group),
                cap_values=sorted(set(r['cap'] for r in group)),
                retraced_runs=sum(len(r['cap_attempts'])>1 for r in group))
            metrics[key]=m
        m=metrics[key]
        if m['state']!='measured':state=m['state']
        elif m['max_tail_pct']>target/10:state='tail_bound_unresolved'
        elif m['rmse_95_bootstrap_pct'][1]<=target:state='pass'
        elif m['rmse_95_bootstrap_pct'][0]>target:state='fail'
        else:state='uncertain'
        outcomes.append(dict(id=name,atoms=item['atoms'],target_rmse_pct=target,state=state,metrics=m,
            calibration_rmse_pct=chosen['rmse_pct']))
    counts={t:{state:sum(o['target_rmse_pct']==t and o['state']==state for o in outcomes) for state in ('pass','uncertain','fail','tail_bound_unresolved','execution_failure','no_calibration_candidate')} for t in (1.,.5)}
    output=dict(complete=True,stage='independent_own_accuracy_results',runs=700,unique_settings=35,
        metrics=list(metrics.values()),outcomes=outcomes,counts=counts,rows_sha256=sha(OUT/'rows.json'),
        uncertainty='20 independent whole runs; 20000 run/reference bootstrap draws. Per-cell intervals, not simultaneous family-wide guarantees.',
        scope='Own static EHSS implementation on this local PC; no external speed ratio or global accuracy guarantee.',
        policy='All failed/uncertain outcomes retained. Do not adjust settings using these final seeds.')
    (OUT/'summary.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    lines=['# 새 18분자: 자체 구현 독립 최종 seed 평가','',
        'Calibration에서 동결한 35개 고유 설정을 새 seed 20회씩, 총 700회 평가했다. 두 목표가 같은 설정을 쓰는 경우 실행을 공유했다. 입력·수치 kernel·budget·cap 확장 규칙을 최종 결과를 본 뒤 바꾸지 않았다.','',
        '판정은 실행별 RMSE의 95% bootstrap 상단이 목표 이하이면 pass, 하단이 목표를 넘으면 fail, 그 사이는 uncertain이다. 표본 잔여 기여 상한이 목표/10을 넘는 경우 별도로 보류한다. 실행 오류·보류를 통계에서 숨기지 않는다.','',
        '| 분자 | 목표 (%) | Rays | 최종 RMSE (%) | 95% 구간 (%) | 판정 | 중앙 시간 (ms, 이 PC) |',
        '|---|---:|---:|---:|---|---|---:|']
    for o in outcomes:
        m=o.get('metrics',{})
        if m.get('state')=='measured':
            lo,hi=m['rmse_95_bootstrap_pct'];lines.append(f"| {o['id']} | {o['target_rmse_pct']} | {m['rays']:,} | {m['rmse_pct']:.4f} | {lo:.4f}–{hi:.4f} | {o['state']} | {1000*m['median_s']:.3f} |")
        else:lines.append(f"| {o['id']} | {o['target_rmse_pct']} | — | — | — | {o['state']} | — |")
    lines += ['',
        '이 표는 자체 구현의 새로운 분자/seed 정확도에 대한 결과다. IMoS의 해당 분자 calibration·동일 PC timing·최종 seed 비교는 별도로 필요하다. 각 CI는 개별 설정의 표본 불확실성을 나타내며 모든 분자에 대한 동시 보장이나 실험 CCS 모델 오차를 포함하지 않는다.','',
        '보류/미충족을 해결하려고 이 최종 cohort의 seed로 budget을 재조정하지 않는다. 필요한 후속 확인은 새로운 설계를 동결한 별도 cohort로 수행한다.','',
        '원자료와 동결 설계: `output/ehss_publication_panel_20260913/own_holdout_v1/`.']
    (ROOT/'docs/EHSS_NEW_PANEL_OWN_HOLDOUT_RESULTS_20260913.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(counts,indent=2))

if __name__=='__main__':main()

from provenance import historical_digest,verify_records
"""Validate and summarize all development controls, including cap limitations."""
from pathlib import Path
import json,hashlib,statistics,math,sys
import numpy as np
from analyze_imos113_rmse import error_metrics
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/ehss_native_ablation_20260913'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    design=json.loads((BASE/'design.json').read_text(encoding='utf-8'))
    rows=json.loads((BASE/'rows.json').read_text(encoding='utf-8'))
    status=json.loads((BASE/'status.json').read_text(encoding='utf-8'))
    assert status['state']=='complete' and status['paired_state_equality']
    assert len(rows)==design['planned_method_runs']==768
    for name,h in design['source_hashes'].items():
        assert historical_digest(ROOT/name)==h,name
    for index,pair in enumerate(design['pairs']):
        a,b=rows[2*index:2*index+2]
        for row,mode in zip((a,b),pair['modes']):
            assert all(row[k]==v for k,v in pair.items()) and row['mode']==mode
            assert math.isclose(row['total_s'],sum(row[k] for k in ('setup_s','source_s','trace_s','readout_s')),rel_tol=1e-12)
        for key in ('omega','pa','tail_bound','unresolved','max_bounces','hit_fraction'):
            assert a[key]==b[key],key
    cells=[];comparisons=[];references={}
    for case in design['cases']:
        name=case['id']
        path=ROOT/'output/ehss_scaling_local_20260913/inputs'/f'{name}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==case['input_sha256']
        ref=json.loads((ROOT/'output/ehss_scaling_local_20260913/results/campaign'/f'{name}.json').read_text(encoding='utf-8'))
        refs=[r['omega'] for r in ref['reference']];reference=float(np.mean(refs))
        references[name]=dict(mean=reference,reference_max_tail_pct=max(r['tail_bound']/reference*100 for r in ref['reference']))
        for sampler in ('iid','sobol'):
            for power in design['powers']:
                group={}
                for mode in ('flat','bvh'):
                    cell=sorted([r for r in rows if (r['id'],r['sampler'],r['power'],r['mode'])==(name,sampler,power,mode)],key=lambda r:r['rep'])
                    assert [r['rep'] for r in cell]==list(range(8))
                    metrics=error_metrics([r['omega'] for r in cell],reference,refs)
                    brute=100*math.sqrt(sum((r['omega']-reference)**2 for r in cell)/8)/reference
                    assert math.isclose(brute,metrics['rmse_pct'],rel_tol=1e-12)
                    stats=dict(id=name,atoms=case['atoms'],sampler=sampler,power=power,rays=2**power,mode=mode,
                        **metrics,**{k+'_median':statistics.median(r[k] for r in cell) for k in ('setup_s','source_s','trace_s','readout_s','total_s')},
                        max_tail_pct=max(r['tail_bound']/reference*100 for r in cell),
                        unresolved_total=sum(r['unresolved'] for r in cell))
                    cells.append(stats);group[mode]=stats
                comparisons.append(dict(id=name,sampler=sampler,rays=2**power,
                    trace_time_ratio=group['flat']['trace_s_median']/group['bvh']['trace_s_median'],
                    total_time_ratio=group['flat']['total_s_median']/group['bvh']['total_s_median']))
    result=dict(complete=True,method_runs=768,cells=cells,comparisons=comparisons,references=references,
        scope='Development-only fixed-budget/cap ablation, not equal-error external acceleration.',
        same_sampled_ray_count=sum(2**p['power'] for p in design['pairs']),
        raw_sha256=hashlib.sha256((BASE/'rows.json').read_bytes()).hexdigest())
    (BASE/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Native EHSS 탐색 × sampling 대조 결과','',
        '2026-09-13. 개발용 실제 분자 6개, 768 method runs 완료. **같은 ray를 사용한 384쌍에서 flat/BVH의 위치·최종 방향·bounce·escape와 CCS가 정확히 일치했다.**', '',
        '아래 표는 16,384 rays, cap 64의 8회 결과다. 시간은 이 PC의 중앙값이다. IMoS 연구실 PC 시간과 직접 나누지 않는다. 각 RMSE는 이전 독립 seed 고표본 reference에 대한 실행별 값이며, 큰 구조의 cap 64 미종료 기여가 포함된 한계가 있다.', '',
        '| 분자 | Atoms | IID RMSE (%) | Sobol RMSE (%) | Sobol flat 총시간 (ms) | Sobol BVH 총시간 (ms) | 총시간비 | Sobol 최대 tail/reference (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for case in design['cases']:
        name=case['id']
        get=lambda sampler,mode:next(c for c in cells if (c['id'],c['sampler'],c['mode'],c['rays'])==(name,sampler,mode,16384))
        iid=get('iid','bvh');sobol=get('sobol','bvh');flat=get('sobol','flat')
        lines.append(f"| {name} | {case['atoms']:,} | {iid['rmse_pct']:.3f} | {sobol['rmse_pct']:.3f} | {flat['total_s_median']*1000:.3f} | {sobol['total_s_median']*1000:.3f} | {flat['total_s_median']/sobol['total_s_median']:.2f} | {sobol['max_tail_pct']:.3f} |")
    lines += ['',
        '탐색만 바꾸면 같은 표본의 CCS는 같으므로 이 차이는 sampling 정확도의 이득이 아니다. IID/Sobol 비교는 같은 물리 입사 측도에서 별도 seed를 사용하며, RMSE 구간과 전체 budget 곡선은 summary.json에 보존했다. 8회 결과만으로 Sobol이 모든 구조에서 우수하다고 단정하지 않는다.', '',
        'Timing 경로에서는 box/sphere counter를 제거했고 counter는 별도 4,096-ray 실행으로 수집했다. 단일 source block, float64, 동일 scalar entry/reflection, 공통 native loop를 유지했다. geometry는 매번 새로 준비했다. 이 결과는 생산 CLI 전체 지연이나 최종 독립 holdout이 아니다.', '',
        '**후속 정확도 조건:** 4AKE·1IGT·1AON에서 cap 64의 미종료 경로가 관측됐다. 이 자료를 그대로 목표 0.5%를 충족한 benchmark라고 부르지 않는다. 동일 high-budget ray의 cap 128/256/512 검사를 별도 기록하고, 최종 비교 cap을 그 근거로 정한다.', '',
        '자료: `output/ehss_native_ablation_20260913/`의 design.json, rows.json, counters.json, summary.json. 재계산: `scripts/analyze_ehss_native_ablation.py`.']
    (ROOT/'docs/EHSS_NATIVE_ABLATION_RESULTS_20260913.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:16]))


if __name__=='__main__':main()

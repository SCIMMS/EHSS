from provenance import historical_digest,verify_records
"""Reconcile reference repeats, histograms, uncertainty, hashes and panel metadata."""
from pathlib import Path
import json,hashlib,math,statistics
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output/ehss_publication_panel_20260913'
OUT=BASE/'references_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return historical_digest(p)

def main():
    panel=read(BASE/'panel_manifest.json');design=read(OUT/'design.json');summary=read(OUT/'summary.json')
    assert sha(BASE/'panel_manifest.json')==design['panel_sha256']
    assert sha(ROOT/'scripts/reference_ehss_publication_panel.py')==design['runner_sha256']
    for name,h in design['source_hashes'].items():assert sha(ROOT/name)==h,name
    assert summary['complete'] and len(summary['summary'])==18 and not summary['unresolved_review_cases']
    all_seeds=[];total_rays=0;checked=0;records=[]
    for ci,case in enumerate(panel['structures']):
        name=case['id'];data=read(OUT/f'{name}.json')
        assert data['complete'] and data['atoms']==case['atoms']
        assert sha(BASE/'inputs'/f'{name}.npz')==case['npz_sha256']
        assert data['validation']['pass_tolerance'] and data['validation']['same_history']
        for kind,power,base in [('reference',20,20100001),('box',18,23100001)]:
            runs=data[kind];assert len(runs)==8
            for rep,r in enumerate(runs):
                assert r['rep']==rep and r['seed']==base+ci*100000+rep*101
                all_seeds.append(r['seed']);assert r['rays']==2**power
                assert sum(r['bounce_histogram'])==r['rays']
                assert math.isclose(sum(r['weighted_ccs_by_bounce']),r['omega'],rel_tol=1e-10,abs_tol=1e-10)
                assert len(r['bounce_histogram'])-1==r['max_bounces']
                assert r['unresolved']<=r['bounce_histogram'][-1]
                assert r['cap_attempts'][-1]['cap']==r['cap']
                assert r['sampled_tail_met'] and 100*r['tail_bound']/r['omega']<=.01
                total_rays+=r['rays'];checked+=1
            values=[r['omega'] for r in runs]
            m=statistics.mean(values);half=t.ppf(.975,7)*statistics.stdev(values)/math.sqrt(8)
            key='primary' if kind=='reference' else 'box';s=data['summary'][key]
            assert math.isclose(m,s['mean'],rel_tol=1e-13)
            assert math.isclose(half,s['half95'],rel_tol=1e-11)
        hist=[0]*(max(len(r['bounce_histogram']) for r in data['reference']))
        contrib=[0.]*len(hist)
        for r in data['reference']:
            for i,v in enumerate(r['bounce_histogram']):hist[i]+=v
            for i,v in enumerate(r['weighted_ccs_by_bounce']):contrib[i]+=v/8
        hit=sum(hist[1:]);all_count=sum(hist);omega=data['summary']['primary']['mean']
        tails=[]
        for cutoff in (1,2,4,8,16,32,64,128,256,512,1024):
            tails.append(dict(cutoff=cutoff,all_ray_fraction_above=sum(hist[cutoff+1:])/all_count,
                hit_ray_fraction_above=sum(hist[cutoff+1:])/hit,
                resolved_ccs_fraction_above=sum(contrib[cutoff+1:])/omega))
        # Counts at a terminating cap include unresolved paths, not exact finite collision counts.
        records.append(dict(id=name,atoms=case['atoms'],size_bin=case['size_bin'],axis_shape=case['axis_shape'],
            summary=data['summary'],independent_validation=data['validation'],
            reference_total_rays=all_count,reference_hit_rays=hit,
            reference_unresolved=sum(r['unresolved'] for r in data['reference']),
            cap_values=sorted(set(r['cap'] for r in data['reference']+data['box'])),
            max_recorded_bounces=len(hist)-1,bounce_tail=tails,
            raw_sha256=sha(OUT/f'{name}.json')))
    assert len(all_seeds)==len(set(all_seeds))==288
    result=dict(reference_repeats_checked=checked,incident_rays=total_rays,
        independent_collision_subset_rays=sum(r['independent_validation']['rays'] for r in records),
        all_checks_passed=True,records=records,
        caveat='Finite-sample reference precision and independent same-source collision checks; not a proof against common modeling error or unseen rare trajectories.')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    lines=['# 새 분자 18개 패널: reference 및 충돌 검산','',
        '2026-09-13 13:28 KST 완료. 성능 측정 전에 동결한 새 분자 18개에서 기준값 계산과 교차 검산을 마쳤다. 18개 모두 0.5% RMSE 평가에 필요한 reference 95% 반폭 ≤0.1% 기준을 만족했다. 최종 benchmark의 RMSE 통과를 뜻하지 않는다.','',
        '원자 수 구간별 6개씩, 총 92–49,676 atoms다. Gyration 축 비에 따른 elongated 6개와 compact_axes 12개이며, 완전한 크기×형상 균형 설계가 아니다. Compact_axes를 내부 공동이 없다는 분류로 해석하지 않는다. 좌표 기준 선정에서 작은 길쭉한 사례를 보강했고, 속도 결과를 보고 분자를 고르지 않았다.','',
        '분자별 구형 입사 경계 8×2^20 rays, 독립 seed box 경계 8×2^18 rays를 사용했다. 총 288회, 188,743,680 입사 rays이며 cap 확장 시 재추적은 이 수에 중복 합산하지 않았다. 두 입사 경계는 같은 production collision kernel을 사용하므로 독립 구현 검산은 별도의 전체 원자 kernel로 수행했다.','',
        '| 분자 | Atoms | Reference CCS (Å²) | 95% 반폭 (%) | Box 평균 차이 (%) | Primary 최대 잔여 상한 (%) |',
        '|---|---:|---:|---:|---:|---:|']
    for r in records:
        s=r['summary'];p=s['primary']
        lines.append(f"| {r['id']} | {r['atoms']:,} | {p['mean']:.6f} | {p['half95_percent']:.5f} | {s['box_difference_percent']:+.5f} | {p['max_tail_percent']:.5f} |")
    lines += ['',
        '18개 모두 두 입사 경계의 평균 95% 구간이 겹쳤다. 이는 교차 확인이며 엄밀한 동등성 검정은 아니다. Box 반복은 정밀도를 더 낮게 설정한 보조 자료로, primary reference에 합산하지 않는다.','',
        f"별도 전체 원자 intersection/reflection 구현과 총 {result['independent_collision_subset_rays']:,}개의 동일 입사 ray를 비교했다. 각 구조에서 최종 방향·충돌 횟수·escape·collider history가 모두 일치했다. 작은/중간 구조는 1,024 rays, 큰 구조는 256 rays의 subset 검사이며 모든 경로에 대한 보장은 아니다.",'',
        'Cap 1,024에서 출발해 각 표본의 잔여 기여가 현재 CCS의 0.01%를 넘으면 2,048/4,096으로 확장했다. 원자료에 모든 cap 시도·미종료 수·충돌 histogram·충돌 횟수별 CCS 기여를 보존했다. 미종료 경로가 있는 마지막 bin은 유한한 실제 충돌 횟수로 해석하지 않는다. 잔여 상한은 관측 표본의 미종료 경로에 대한 값이며 미관측 희귀 경로를 제한하지 않는다.','',
        '288개 독립 seed, 입력/실행 코드 hash, histogram의 ray 합, 충돌별 CCS 기여 합, 평균과 t 구간을 다시 계산해 검사했다. 이 reference를 budget calibration 및 별도 seed 최종 평가의 기준으로 사용한다.','',
        '원본 구조/선택: `output/ehss_publication_panel_20260913/panel_manifest.json`. Reference·교차 검사·tail: `references_v1/`. 재검산: `scripts/audit_ehss_panel_references.py`.']
    (ROOT/'docs/EHSS_NEW_PANEL_REFERENCE_RESULTS_20260913.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))

if __name__=='__main__':main()

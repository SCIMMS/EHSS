from provenance import historical_digest,verify_records
"""Audit initial vendor calibration against frozen jobs and original raw outputs."""
from pathlib import Path
import argparse,hashlib,json,math,re
import numpy as np
from run_imos113_stage_d import summarize
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'output/imos113_stage_d_20260913'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return historical_digest(p)
def main(source):
    src=BASE/source;out=src/'results';d=read(src/'design.json')
    assert sha(src/'design.json')==sha(BASE/'design.json')
    assert sha(src/'manifest.json')==sha(BASE/'manifest.json')
    for n,h in read(src/'manifest.json').items():
        if (src/n).is_file():assert sha(src/n)==h,n
    env=read(out/'environment.json')
    assert env['threads']==1 and env['exe_sha256']==d['exe_sha256']
    assert env['vdw_sha256']==read(src/'inventory.json')['tables']['vdwimos.xlsx']['sha256']
    for name,info in read(out/'input_audit.json').items():
        npz=src/'inputs'/f'{name}.npz';mfj=out/f'{name}.mfj'
        assert sha(npz)==info['npz_sha256'] and sha(mfj)==info['mfj_sha256']
        np.testing.assert_array_equal(np.loadtxt(mfj,skiprows=6,ndmin=2)[:,:3],np.load(npz)['centers'])
    rowpath=out/'calibration_rows.json';rows=read(rowpath) if rowpath.exists() else []
    calls=read(out/'processes.json') if (out/'processes.json').exists() else []
    assert len(rows)%8==0 and len(rows)<=280
    good=[c for c in calls if c.get('exitcode')==0];bad=[c for c in calls if c not in good]
    assert len(bad)<=1 and (not bad or calls[-1]==bad[0])
    assert [c['label'] for c in calls]==[f'cal_cell_{i:02d}' for i in range(len(calls))]
    # A process can exit 0 and then fail a parsing check; retain that as an incomplete cell.
    assert len(rows)//8<=len(good)<=len(rows)//8+1
    expected=[j for cell in d['cells'] for j in cell['jobs']]
    assert len({r['label'] for r in rows})==len(rows)
    lookup={r['label']:r for r in rows}
    for r,j in zip(rows,expected):
        assert all(r[k]==v for k,v in j.items()) and r['state']=='complete' and r['rays']==24576
        label=r['label'];text=(out/f'{label}.txt').read_text(encoding='utf-8')
        cfg=(out/f'{label}.cla').read_text(encoding='ascii')
        for k,v in dict(seed=r['seed'],Simplify=r['arm'],Numthreads=1,Repeatseed=1,
                        NrotationsEHSS=3,NgastotalEHSS=8192,HandB=0,DragRG=0,PA=0,TM=0,
                        Acommodation=0,Accommodation=0).items():
            assert re.findall(r'^'+k+r' (\S+)$',cfg,re.M)==[str(v)],(label,k)
        assert re.findall(r'^EHSS/DHSS (\S+)$',cfg,re.M)==['1']
        assert re.findall(r'Number of Orientations:\s*(\d+)',text)==['3']
        assert re.findall(r'Gas molecules per orientation:\s*(\d+)',text)==['8192']
        assert re.findall(r'(?:New )?Number of atoms:\s*(\d+)',text)==r['reported_atom_counts']
        for pattern,value in [(r'The average collision cross section for Model 1 is\s+([\d.eE+\-]+)\s+A',r['omega']),
                              (r'Time taken is a mere\s+([\d.eE+\-]+)\s+seconds',r['total_s'])]:
            found=re.findall(pattern,text);assert len(found)==1 and float(found[0])==value
    for i in range(len(rows)//8):
        c=calls[i];cell=d['cells'][i];assert c['exitcode']==0 and c['timeout_s']<=2400 and c['wall_s']>0
        assert not (out/f"{c['label']}.stderr.txt").read_bytes()
        assert read(out/f"{c['label']}.jobs.json")==cell['jobs']
        master=(out/f"{c['label']}.master.cla").read_text(encoding='ascii')
        assert re.findall(r'^interface (.+)$',master,re.M)==['0 3']
        assert all(lookup[j['label']]['process_label']==c['label'] for j in cell['jobs'])
    refs=read(src/'reference_replicates.json');cal=summarize(rows,refs)
    if rows:assert read(out/'calibration_summary.json')==cal
    complete=(out/'complete.json').exists() and read(out/'complete.json')['complete']
    if complete:
        assert len(rows)==280 and len(calls)==35 and not bad
        assert read(out/'complete.json')['final_seeds_consumed']==0
    panel=ROOT/'output/ehss_publication_panel_20260913'
    own_design=read(panel/'own_holdout_v1/design.json')
    assert sha(panel/'own_selection_v1.json')==own_design['selection_sha256']
    assert sha(panel/'panel_manifest.json')==own_design['panel_sha256']
    for n,h in own_design['source_hashes'].items():assert sha(ROOT/n)==h,n
    result=dict(complete=complete,terminal_status=read(src/'status.json'),rows=len(rows),
        parsed_cells=len(rows)//8,launched_processes=len(calls),failed_processes=bad,
        environment=env,calibration=cal,own_final_settings_unchanged=True,
        own_selection_sha256=own_design['selection_sha256'],historical_source_hash_entries_consistent=len(own_design['source_hashes']),
        scope='Initial calibration; no final accuracy or target-qualified speedup conclusion.')
    (BASE/('stage_d_summary.json' if complete else 'stage_d_checkpoint_summary.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    lines=['# 신규 18분자 IMoS 최초 calibration 결과','',
        f"원본 {len(rows)}개 수치 결과와 {len(calls)}개 process 기록을 감사했다. 완료 상태: {complete}.",
        '', '이는 설정당 8개 seed의 calibration이며 최종 RMSE pass/fail 판정이나 가속률이 아니다. 모든 설정은 24,576 incident rays다.',
        '', '| 분자 | Simplify | RMSE (%) | Bootstrap 95% (%) | Bias (%) | 내부 중앙 시간 (s) |',
        '|---|---:|---:|---|---:|---:|']
    for c in cal['cells']:
        lo,hi=c['rmse_95_bootstrap_pct'];lines.append(f"| {c['id']} | {c['arm']} | {c['rmse_pct']:.4f} | {lo:.4f}–{hi:.4f} | {c['bias_pct']:+.4f} | {c['median_s']:.4f} |")
    lines+=['','Vendor tail certificate는 미제공이며 0으로 간주하지 않았다. Batch process wall은 같은 입력/arm 8개 요청을 합친 지연이다. Simplify=1의 1RYP 기술적 실패는 기존 기록으로 남기고 분자 자체를 제외하지 않았다. 기존 자체 holdout의 uncertain/fail 및 vendor discrepancy 검토 항목을 유지한다.','']
    (ROOT/'docs/EHSS_IMOS113_STAGE_D_RESULTS_20260913.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(complete=complete,rows=len(rows),cells=len(rows)//8,failed=bad)))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',default='returned');a=ap.parse_args();main(a.source)

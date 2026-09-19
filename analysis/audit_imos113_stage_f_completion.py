from provenance import historical_digest,verify_records
"""Read-only numerical audit of the final Stage F recovery archive; no simulations."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib, json, re, zipfile
import numpy as np
from run_imos113_stage_f import validate_design, summarize
from run_imos113_stage_f_recovery import parse_result

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'output/imos113_stage_f_recovery_20260913'
SRC = BASE / 'returned'
ORIGINAL = ROOT / 'output/imos113_stage_f_20260913'

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return historical_digest(p)

def main():
    verify_records(ROOT)
    for name, prepared in [('design.json', ORIGINAL), ('manifest.json', ORIGINAL),
                           ('recovery_manifest.json', BASE)]:
        assert sha(SRC/name) == sha(prepared/name)
    omitted = []
    verified = 0
    for name, h in read(SRC/'manifest.json').items():
        if (SRC/name).is_file():
            assert sha(SRC/name) == h, name
            verified += 1
        else: omitted.append(name)
    # Historical source bytes are omitted. Only their recorded hash labels are compared.
    assert sum(n.startswith('src/') for n in omitted)==175
    for n in omitted: assert historical_digest(SRC/n) == read(SRC/'manifest.json')[n], n
    for n, h in read(SRC/'recovery_manifest.json').items(): assert sha(SRC/n) == h, n
    design = read(SRC/'design.json'); validate_design(design)
    recovery = read(SRC/'recovery_plan.json')
    parent = ORIGINAL/'failed_attempt_01'
    for n, h in recovery['parent_hashes'].items():
        p = (ORIGINAL/'salvaged_outputs'/Path(n).name) if n.startswith('imos113/savefolder/') else parent/n
        assert sha(p) == h, n
    assert read(SRC/'recovery_provenance.json')['original_parent_hashes'] == recovery['parent_hashes']
    out = SRC/'results'; rows = read(out/'calibration_rows.json'); calls = read(out/'processes.json')
    done = read(out/'complete.json'); status = read(SRC/'status.json')
    assert status['state'] == 'complete' and done['complete']
    assert not (SRC/'error.txt').exists()
    assert done['calibration_runs'] == len(rows) == 464 and done['cells'] == 58
    assert len(calls) == done['processes'] == 71
    assert done['new_runs'] == 250 and done['recovered_outputs_from_original_timeout'] == 2
    assert done['final_seeds_consumed'] == done['automatic_further_waves'] == 0
    assert len({r['label'] for r in rows}) == 464
    assert rows[:214] == read(SRC/'preserved_rows.json')
    assert rows[:212] == read(parent/'results/calibration_rows.json')
    assert calls[:36] == read(parent/'results/processes.json')
    env = read(out/'environment.json')
    assert env['threads'] == 1 and env['exe_sha256'] == design['exe_sha256']
    assert env['vdw_sha256'] == read(SRC/'inventory.json')['tables']['vdwimos.xlsx']['sha256']
    for name, info in read(out/'input_audit.json').items():
        npz = SRC/'inputs'/f'{name}.npz'; mfj = out/f'{name}.mfj'
        assert sha(npz) == info['npz_sha256'] and sha(mfj) == info['mfj_sha256']
        np.testing.assert_array_equal(np.loadtxt(mfj,skiprows=6,ndmin=2)[:,:3], np.load(npz)['centers'])
    expected = [j for b in design['batches'] for j in b['jobs']]
    for r, j in zip(rows, expected):
        assert all(r[k] == v for k,v in j.items()), j['label']
        assert r['state'] == 'complete' and r['rays'] == 3*r['n']
        parsed = parse_result(out/f"{j['label']}.txt", j)
        assert all(r[k] == v for k,v in parsed.items())
        cfg = (out/f"{j['label']}.cla").read_text(encoding='ascii')
        for k,v in dict(seed=j['seed'], Simplify=j['arm'], Numthreads=1, Repeatseed=1,
                        NrotationsEHSS=3, NgastotalEHSS=j['n'], HandB=0, DragRG=0,
                        PA=0, TM=0, Acommodation=0, Accommodation=0).items():
            assert re.findall(r'^'+k+r' (\S+)$',cfg,re.M) == [str(v)]
        assert re.findall(r'^EHSS/DHSS (\S+)$',cfg,re.M) == ['1']
    lookup = {r['label']:r for r in rows}
    for i,(call,batch) in enumerate(zip(calls,design['batches'])):
        label = batch['label']; assert call['label'] == label
        assert call['wall_s'] > 0
        assert read(out/f'{label}.jobs.json') == batch['jobs']
        assert not (out/f'{label}.stderr.txt').read_bytes()
        stdout = (out/f'{label}.stdout.txt').read_text(encoding='utf-8')
        if len(batch['jobs']) > 1:
            assert len(re.findall(r'Finnished running cla file number \d+',stdout)) == len(batch['jobs'])
        else: assert 'Time taken is a mere' in stdout
        assert all(lookup[j['label']]['process_label'] == label for j in batch['jobs'])
        if i != 35: assert call['exitcode'] == 0 and call['timeout_s'] <= 2400
        if i >= 36:
            assert call['state'] == 'exited' and call['natural_process_exit']
            assert not call['forced_shutdown'] and call['outputs_verified_complete']
    anomalies = [c for c in calls if c.get('state') in ('timeout','complete_outputs_forced_shutdown')]
    assert anomalies == done['process_anomalies'] == [calls[35]]
    cal = summarize(rows,read(SRC/'reference_replicates.json'))
    assert cal == read(out/'calibration_summary.json')
    # Independent arithmetic identity check, without resampling or new tracing.
    refs = read(SRC/'reference_replicates.json')
    for cell in cal['cells']:
        values = np.array([r['omega'] for r in rows if (r['id'],r['arm'],r['n']) == (cell['id'],cell['arm'],cell['n'])])
        reference = np.mean(refs[cell['id']]); errors = 100*(values-reference)/reference
        np.testing.assert_allclose(np.sqrt(np.mean(errors**2)),cell['rmse_pct'],rtol=1e-10)
        np.testing.assert_allclose(cell['rmse_pct']**2,cell['bias_pct']**2+cell['sd_pct']**2*7/8,rtol=1e-10)
    combined = []; combined_rows = []; parent_sources = []
    for stage in ('d','e'):
        path = ROOT/f'output/imos113_stage_{stage}_20260913/returned/results'
        combined += read(path/'calibration_summary.json')['cells']
        combined_rows += read(path/'calibration_rows.json')
        parent_sources += [path/'calibration_summary.json',path/'calibration_rows.json']
    combined_rows += rows
    assert len(combined_rows) == len({r['label'] for r in combined_rows}) == 1056
    combined += cal['cells']
    assert len({(c['id'],c['arm'],c['n']) for c in combined}) == len(combined) == 132
    coverage = {}
    names = sorted({c['id'] for c in combined}); assert len(names) == 18
    for target in (1.,.5):
        eligible = sorted({c['id'] for c in combined if c['rmse_95_bootstrap_pct'][1] <= target})
        coverage[str(target)] = dict(molecules_with_candidate=len(eligible),eligible=eligible,
                                    without_candidate=sorted(set(names)-set(eligible)))
    start = datetime.fromisoformat(read(BASE/'remote_launch_observation.json')['remote_status_time_kst'])
    end = datetime.fromisoformat(status['time'])
    result = dict(complete=True,terminal_status=status,original_archive_sha256=read(BASE/'final_archive_pointer.json')['sha256'],
        rows=464,cells=58,processes=71,preserved_rows=214,new_rows=250,missing_rows=0,duplicate_rows=0,
        successful_natural_exit_processes=70,recovery_natural_exit_processes=35,new_process_anomalies=0,
        original_process_anomalies=anomalies,recovery_elapsed_s=(end-start).total_seconds(),
        recovery_process_wall_sum_s=sum(c['wall_s'] for c in calls[36:]),
        original_process_wall_sum_s=sum(c['wall_s'] for c in calls[:36]),
        archive_manifest_files_verified=verified,historical_source_hash_entries_consistent=len(omitted),
        omitted_remote_source_files_not_retrieved=omitted,environment=env,
        combined_vendor_calibration_rows=1056,combined_vendor_cells=132,
        exploratory_calibration_candidate_coverage=coverage,calibration=cal,
        scope='Calibration only. No new rays, vendor final seeds, timing replay or subsequent wave. Candidate coverage is not independent validation.',
        provenance={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),SRC/'design.json',out/'calibration_rows.json',out/'processes.json',out/'calibration_summary.json',*parent_sources]})
    (BASE/'completion_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('calibration','omitted_remote_source_files_not_retrieved','provenance')},indent=2))

if __name__ == '__main__': main()

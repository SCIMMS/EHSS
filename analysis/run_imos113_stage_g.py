from pathlib import Path
import math, os, statistics, subprocess, time, traceback, uuid, zipfile
from imos113_campaign_io import read, save, sha
from run_imos113_stage_f_recovery import parse_result
from analyze_imos113_rmse import error_metrics

def validate_design(d, selection):
    assert d['target_rmse_pct'] == selection['target_rmse_pct'] == 2.0
    assert len(selection['settings']) == 36 and len(d['panel_ids']) == 18
    settings = {(s['method'], s['id']): s for s in selection['settings']}
    assert len(settings) == 36
    seen = set(d['previous_recorded_seeds'])
    new = set()
    labels = set()
    final = []
    timing = []
    for p in d['process_plan']:
        assert p['method'] in ('own', 'imos') and 0 < p['timeout_s'] <= 2400
        assert len(p['jobs']) in range(1, 19)
        for j in p['jobs']:
            assert j['label'] not in labels
            labels.add(j['label'])
            assert j['method'] == p['method']
            if p['phase'] == 'warmup':
                assert j['id'] == 'sphere' and j['n'] == 16
            else:
                s = settings[j['method'], j['id']]
                assert j['n'] == s['n'] and j['arm'] == s['arm']
            seeds = [j['seed'] + 10007 * k for k in range(3)] if j['method'] == 'own' else [j['seed']]
            assert not seen.intersection(seeds)
            if p['phase'] != 'timing' or p['mode'] == 'single':
                assert not new.intersection(seeds)
                new.update(seeds)
            if p['phase'] == 'final':
                final.append(j)
            if p['phase'] == 'timing':
                timing.append(j)
    assert len(final) == 720 and len(timing) == 360 and (len(d['process_plan']) == 281)
    for key in settings:
        assert sorted((j['rep'] for j in final if (j['method'], j['id']) == key)) == list(range(20))
    for b in range(5):
        for method in ('imos', 'own'):
            pp = [p for p in d['process_plan'] if p['phase'] == 'timing' and p['block'] == b and (p['method'] == method)]
            single = [j for p in pp if p['mode'] == 'single' for j in p['jobs']]
            batch = [j for p in pp if p['mode'] == 'batch' for j in p['jobs']]
            fields = lambda j: tuple((j[k] for k in ('id', 'n', 'arm', 'seed', 'rep', 'method')))
            assert len(single) == len(batch) == 18 and {fields(j) for j in single} == {fields(j) for j in batch}
    assert d['maximum_method_executions'] == 1081 and d['calibration_runs'] == 0
    assert d['final_repeats'] == 20 and d['timing_blocks'] == 5

def final_summary(rows, selection, refs):
    outcomes = []
    for s in selection['settings']:
        group = sorted([r for r in rows if r['method'] == s['method'] and r['id'] == s['id']], key=lambda r: r['rep'])
        assert len(group) == 20 and [r['rep'] for r in group] == list(range(20))
        ref = statistics.mean(refs[s['id']])
        m = error_metrics([r['omega'] for r in group], ref, refs[s['id']])
        tail = max((r.get('tail_bound', 0.0) for r in group)) / ref * 100 if s['method'] == 'own' else None
        lo, hi = m['rmse_95_bootstrap_pct']
        target = selection['target_rmse_pct']
        state = 'pass' if hi <= target else 'fail' if lo > target else 'uncertain'
        if tail is not None and tail > target / 10:
            state = 'tail_unresolved'
        outcomes.append(dict(id=s['id'], method=s['method'], arm=s['arm'], n=s['n'], rays=3 * s['n'], state=state, target_rmse_pct=target, metrics=m, max_sampled_tail_pct=tail))
    qualified = [name for name in sorted(refs) if all((o['state'] == 'pass' for o in outcomes if o['id'] == name))]
    return dict(complete=True, runs=720, outcomes=outcomes, both_methods_pass=qualified, note='Fresh independent cohort at a newly chosen 2% target. Prior 1%/0.5% outcomes remain unchanged.')

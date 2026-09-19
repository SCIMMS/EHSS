from pathlib import Path
import os, time, traceback, uuid, zipfile
from imos113_campaign_io import read, save, sha
from run_imos113_stage_e import summarize as original_summarize

def summarize(rows, refs):
    result = original_summarize(rows, refs)
    result['stage'] = 'second_finite_extension_calibration_only'
    return result

def validate_design(d):
    assert d['maximum_method_executions'] == 464 and len(d['cells']) == 58 and (len(d['batches']) == 71)
    assert d['elapsed_guard_s'] == 28800
    expected = [j for c in d['cells'] for j in c['jobs']]
    actual = [j for b in d['batches'] for j in b['jobs']]
    assert expected == actual and len({j['label'] for j in actual}) == 464
    seen = {}
    for c in d['cells']:
        assert c['n'] in (4096, 16384, 131072) and len(c['jobs']) == 8
        assert [j['rep'] for j in c['jobs']] == list(range(8))
        assert (c['id'], c['arm']) != ('1RYP', 1)
        for j in c['jobs']:
            assert all((j[k] == c[k] for k in ('id', 'arm', 'n')))
            assert j['seed'] not in d['previous_recorded_seeds']
            key = (j['id'], j['n'], j['rep'])
            assert j['seed'] not in seen or seen[j['seed']] == key
            seen[j['seed']] = key
    assert all((1 <= len(b['jobs']) <= 8 and 0 < b['timeout_s'] <= 2400 for b in d['batches']))

from pathlib import Path
import os, statistics, time, traceback, zipfile, math
from imos113_campaign_io import read, save
from analyze_imos113_rmse import error_metrics

def summarize(rows, refs):
    cells = []
    for name, arm in sorted({(r['id'], r['arm']) for r in rows}):
        g = sorted([r for r in rows if (r['id'], r['arm']) == (name, arm)], key=lambda r: r['rep'])
        if len(g) != 8:
            continue
        assert [r['rep'] for r in g] == list(range(8))
        rr = refs[name]
        reference = statistics.mean(rr)
        m = error_metrics([r['omega'] for r in g], reference, rr)
        m.update(id=name, arm=arm, method='imos', n=8192, rays=24576, reference=reference, median_s=statistics.median((r['total_s'] for r in g)), reported_atom_counts=[r['reported_atom_counts'] for r in g], tail_certificate='Not exported by IMoS; missing is not zero')
        m['targets'] = [dict(target_rmse_pct=t, calibration_eligible=m['rmse_95_bootstrap_pct'][1] <= t, next_n=2048 if m['rmse_95_bootstrap_pct'][1] <= t else 32768) for t in (1.0, 0.5)]
        se = math.sqrt(statistics.variance([r['omega'] for r in g]) / 8 + statistics.variance(rr) / len(rr))
        m['persistent_difference_review'] = abs(m['mean'] - reference) > 3 * se and abs(m['bias_pct']) > 1
        cells.append(m)
    return dict(stage='initial_calibration_only', runs=len(rows), complete_cells=len(cells), cells=cells, interpretation='Eight-seed exploratory calibration against frozen scalar references. No final RMSE verdict or speedup.', next_steps='Review runtime and discrepancy flags, then apply the prespecified finite grid; freeze selection before fresh final seeds.')

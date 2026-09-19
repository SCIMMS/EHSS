from pathlib import Path
import os, statistics, time, traceback, zipfile, math
from imos113_campaign_io import read, save, sha
from analyze_imos113_rmse import error_metrics

def summarize(rows, refs):
    cells = []
    for name, arm, n in sorted({(r['id'], r['arm'], r['n']) for r in rows}):
        g = sorted([r for r in rows if (r['id'], r['arm'], r['n']) == (name, arm, n)], key=lambda r: r['rep'])
        if len(g) != 8:
            continue
        assert [r['rep'] for r in g] == list(range(8))
        rr = refs[name]
        reference = statistics.mean(rr)
        m = error_metrics([r['omega'] for r in g], reference, rr)
        m.update(id=name, arm=arm, method='imos', n=n, rays=3 * n, reference=reference, median_s=statistics.median((r['total_s'] for r in g)), reported_atom_counts=[r['reported_atom_counts'] for r in g], tail_certificate='Not exported by IMoS; missing is not zero')
        se = math.sqrt(statistics.variance([r['omega'] for r in g]) / 8 + statistics.variance(rr) / len(rr))
        m['persistent_difference_review'] = abs(m['mean'] - reference) > 3 * se and abs(m['bias_pct']) > 1
        cells.append(m)
    return dict(stage='first_finite_extension_calibration_only', runs=len(rows), complete_cells=len(cells), cells=cells)

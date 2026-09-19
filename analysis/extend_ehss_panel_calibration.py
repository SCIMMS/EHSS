from pathlib import Path
import argparse, json, math, hashlib, random, time, traceback
from analyze_imos113_rmse import error_metrics
import numpy as np

def choose(cells, used_bridges):
    requests = {}
    for name in sorted(set((c['id'] for c in cells))):
        group = sorted([c for c in cells if c['id'] == name], key=lambda c: c['n'])
        for target in (1.0, 0.5):
            eligible = [c for c in group if c['rmse_95_bootstrap_pct'][1] <= target and c['tail_bound_pct'] <= target / 10]
            budget = None
            kind = None
            if not eligible:
                if group[-1]['n'] < 262144:
                    budget = min(262144, 4 * group[-1]['n'])
                    kind = 'upward_grid'
            else:
                first = min(eligible, key=lambda c: c['n'])
                lower = [c for c in group if c['n'] < first['n']]
                if not lower and first['n'] > 256:
                    budget = max(256, first['n'] // 4)
                    kind = 'downward_grid'
                elif lower and (name, target) not in used_bridges:
                    proposed = math.isqrt(first['n'] * lower[-1]['n'])
                    if proposed * proposed == first['n'] * lower[-1]['n'] and proposed not in [c['n'] for c in group] and (proposed & proposed - 1 == 0):
                        budget = proposed
                        kind = 'one_geometric_midpoint'
            if budget is not None:
                requests.setdefault((name, budget), []).append(dict(target_rmse_pct=target, kind=kind))
    return requests

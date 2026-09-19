from pathlib import Path
import math, re, shutil, subprocess, time, traceback
from imos113_campaign_io import read, save, sha

def parse_result(path, job):
    txt = path.read_text(encoding='utf-8')
    for key, value in dict(seed=job['seed'], Simplify=job['arm'], NrotationsEHSS=3, NgastotalEHSS=job['n'], Numthreads=1, Repeatseed=1, HandB=0, DragRG=0, PA=0, TM=0, Accommodation=0, Acommodation=0).items():
        assert re.findall('^' + key + ' (\\S+)$', txt, re.M) == [str(value)], (path.name, key)
    assert re.findall('^File: (\\S+) and', txt, re.M) == [job['id'] + '.mfj']
    assert re.findall('Number of Orientations:\\s*(\\d+)', txt) == ['3']
    assert re.findall('Gas molecules per orientation:\\s*(\\d+)', txt) == [str(job['n'])]

    def number(pattern):
        v = re.findall(pattern, txt)
        assert len(v) == 1
        x = float(v[0])
        assert math.isfinite(x) and x >= 0
        return x
    return dict(omega=number('The average collision cross section for Model 1 is\\s+([\\d.eE+\\-]+)\\s+A'), total_s=number('Time taken is a mere\\s+([\\d.eE+\\-]+)\\s+seconds'), reported_atom_counts=re.findall('(?:New )?Number of atoms:\\s*(\\d+)', txt))

"""Rerun selected own-method jobs from an archived external-comparison spec."""
from pathlib import Path
import sys,os,argparse,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ.setdefault(name,'1')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--limit',type=int,default=None,help='Optionally rerun only the first jobs')
    a=p.parse_args()
    if a.output.exists():p.error('Output exists; select a new output file')
    if a.limit is not None and a.limit<1:p.error('--limit must be positive')
    import numpy as np
    from ehss.cli import read_xyz,radius_table
    from ehss.geometry import Spheres
    from ehss.protocol import run
    s=json.loads(a.spec.read_text(encoding='utf-8'));rows=[]
    for job in s['jobs'][:a.limit]:
        f=a.spec.resolve().parent/job['xyz']
        assert hashlib.sha256(f.read_bytes()).hexdigest()==job['input_sha256']
        frames=read_xyz(f);assert len(frames)==1
        frame=frames[0];r=radius_table();r.update(s['bare_radii'])
        spheres=Spheres(frame.coordinates,np.array([r[e]+s['probe_radius'] for e in frame.elements]),deduplicate=False)
        rows.append(dict(job,**run(spheres,job['n'],job['seed'])))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(rows=rows,source_spec_sha256=hashlib.sha256(a.spec.read_bytes()).hexdigest(),scope='Numerical protocol replay in the standalone EHSS package. New timings are not the archived benchmark timings.'),indent=2),encoding='utf-8')
    print(f'Replayed {len(rows)} own-method jobs: {a.output}')

if __name__=='__main__':main()

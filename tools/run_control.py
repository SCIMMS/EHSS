"""Run one explicit exhaustive/BVH and IID/Sobol control from a retained NPZ."""
from pathlib import Path
import sys,argparse,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('npz',type=Path);p.add_argument('--search',choices=['flat','bvh'],required=True)
    p.add_argument('--sampler',choices=['iid','sobol'],required=True);p.add_argument('--rays',type=int,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--cap',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Output exists')
    if a.rays<1 or a.rays&(a.rays-1):p.error('--rays must be a positive power of two')
    import numpy as np
    from ehss.geometry import Spheres
    from ehss.ablation import NativeAblation,incident_source
    with np.load(a.npz,allow_pickle=False) as d:s=Spheres(d['centers'],d['radii'],deduplicate=False)
    engine=NativeAblation(s,a.search);source=incident_source(s,a.rays.bit_length()-1,a.seed,a.sampler)
    result=engine.trace(source,a.cap)
    record=dict(search=a.search,sampler=a.sampler,rays=a.rays,seed=a.seed,cap=a.cap,
        omega=result.omega,tail_bound=result.tail_bound,bounces=np.bincount(result.bounces).tolist(),
        scope='New numerical control; not a historical timing observation')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(a.output)

if __name__=='__main__':main()

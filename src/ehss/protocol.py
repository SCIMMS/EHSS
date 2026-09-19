"""Three-block sampling and finite cap extension used in the external benchmark."""
import time
import numpy as np
from .static import PreparedStaticCPUEHSS
from .state import EHSSSource,external_source

def run(spheres,n,seed):
    if type(n) is not int or n<16 or n&(n-1):raise ValueError('n must be a power of two >=16')
    tick=time.perf_counter();prepared=PreparedStaticCPUEHSS(spheres);setup=time.perf_counter()-tick
    tick=time.perf_counter()
    blocks=[external_source(spheres,n.bit_length()-1,seed+10007*j) for j in range(3)]
    arrays={k:np.concatenate([getattr(b,k) for b in blocks]) for k in ('origins','directions','incoming','weights','last_atom','initial_bounces')}
    arrays['weights']/=3
    source=EHSSSource(**arrays,convention='Three independent isotropic Sobol blocks')
    source_s=time.perf_counter()-tick
    attempts=[];trace_s=0.;readout_s=0.
    for cap in (512,1024,2048,4096):
        tick=time.perf_counter();result=prepared.engine.trace(source,cap);trace_s+=time.perf_counter()-tick
        tick=time.perf_counter();omega=result.omega;tail=result.tail_bound
        histogram=np.bincount(result.bounces);ledger=np.bincount(result.bounces,weights=result.contributions)
        readout_s+=time.perf_counter()-tick
        relative_tail=100*tail/max(omega,np.finfo(float).tiny)
        attempts.append(dict(cap=cap,omega=omega,tail_bound=tail,relative_tail_pct=relative_tail,unresolved=int(result.unresolved.sum())))
        if relative_tail<=.05:break
    return dict(omega=omega,cap=cap,cap_attempts=attempts,tail_bound=tail,
        tail_relative_pct=relative_tail,sampled_tail_met=relative_tail<=.05,
        unresolved=int(result.unresolved.sum()),rays=len(source.weights),
        setup_s=setup,source_s=source_s,trace_s=trace_s,readout_s=readout_s,
        total_s=setup+source_s+trace_s+readout_s,setup_breakdown=prepared.setup,
        bounce_histogram=histogram.tolist(),weighted_ccs_by_bounce=ledger.tolist())

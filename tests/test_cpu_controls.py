import numpy as np
import numba
import pytest
from ehss.geometry import Spheres
from ehss.state import EHSSSource,external_source
from ehss.static import PreparedStaticCPUEHSS
from ehss.cpu import CPUEHSSTracer

@pytest.mark.parametrize('cap',[1,4,64])
def test_scalar_vector_and_thread_controls(cap):
    rng=np.random.default_rng(88271)
    spheres=Spheres(rng.normal(size=(29,3))*3,rng.uniform(.8,1.5,29))
    model=PreparedStaticCPUEHSS(spheres).model
    source=external_source(spheres,9,781)
    baseline=CPUEHSSTracer(model).trace(source,cap,True)
    before=numba.get_num_threads()
    for threads in [1,min(2,numba.config.NUMBA_NUM_THREADS)]:
        for scalar in [True,False]:
            actual=CPUEHSSTracer(model,threads=threads,scalar=scalar).trace(source,cap,True)
            for k in ['escaped','unresolved','bounces','collider_ids']:
                np.testing.assert_array_equal(getattr(actual,k),getattr(baseline,k))
            if scalar:np.testing.assert_array_equal(actual.outgoing,baseline.outgoing)
            else:np.testing.assert_allclose(actual.outgoing,baseline.outgoing,rtol=1e-9,atol=1e-8)
    assert numba.get_num_threads()==before

def test_unchanged_coordinates_are_owned_and_mutation_is_rejected():
    s=Spheres([[0.,0.,0.],[4.,0.,0.]],[1.,1.],deduplicate=False)
    prepared=PreparedStaticCPUEHSS(s)
    source=external_source(s,7,81)
    before=prepared.engine.trace(source,64)
    s.centers[:]+=100
    np.testing.assert_array_equal(prepared.engine.trace(source,64).outgoing,before.outgoing)
    prepared.model.spheres.centers[:]+=1
    with pytest.raises(ValueError,match='Geometry changed'):prepared.engine.trace(source,64)

"""Ray-box intervals and vector reflection used by the EHSS controls."""
import numpy as np
from numba import njit

@njit(cache=True)
def box_interval(o,d,lo,hi):
    near=0.; far=np.inf
    for k in range(3):
        if d[k]==0.:
            if o[k]<lo[k] or o[k]>hi[k]:
                return np.inf,-np.inf
        else:
            a=(lo[k]-o[k])/d[k]; b=(hi[k]-o[k])/d[k]
            near=max(near,min(a,b)); far=min(far,max(a,b))
    if far<near:
        return np.inf,-np.inf
    return near,far


@njit(cache=True)
def reflect(o, d, atom, distance, world, radii):
    o[:] = o+distance*d
    normal = o-world[atom]; normal /= np.sqrt(np.dot(normal, normal))
    o[:] = world[atom]+radii[atom]*normal
    d[:] = d-2*np.dot(d, normal)*normal
    d[:] /= np.sqrt(np.dot(d, d))


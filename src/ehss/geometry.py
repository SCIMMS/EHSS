"""Atomic collision spheres and isotropic direction coordinates."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Spheres:
    centers: np.ndarray
    radii: np.ndarray
    deduplicate: bool = True

    def __post_init__(self):
        c = np.ascontiguousarray(self.centers, dtype=np.float64)
        r = np.ascontiguousarray(self.radii, dtype=np.float64)
        if c.ndim != 2 or c.shape[1] != 3 or r.shape != (len(c),) or len(c) == 0:
            raise ValueError("Expected nonempty centers (N,3) and radii (N,).")
        if not np.isfinite(c).all() or not np.isfinite(r).all() or np.any(r <= 0):
            raise ValueError("Finite centers and positive finite radii required.")
        # Exact duplicates need a single surface owner. Keep first occurrence.
        if self.deduplicate:
            _, ids = np.unique(np.column_stack((c, r)), axis=0, return_index=True)
            ids.sort()
        else:
            # Preserve supplied atom identities when requested.
            ids = np.arange(len(c))
        object.__setattr__(self, "centers", c[ids].copy())
        object.__setattr__(self, "radii", r[ids].copy())

    @property
    def area(self):
        return float(4 * np.pi * np.dot(self.radii, self.radii))


def unit_sphere(uv):
    z = 1 - 2 * uv[:, 0]
    phi = 2 * np.pi * uv[:, 1]
    rho = np.sqrt(np.maximum(0, 1 - z * z))
    return np.column_stack((rho * np.cos(phi), rho * np.sin(phi), z))


def tangent_frames(normals):
    axes = np.zeros_like(normals)
    axes[:, 2] = 1
    axes[np.abs(normals[:, 2]) > .9] = [1, 0, 0]
    t = np.cross(axes, normals)
    t /= np.linalg.norm(t, axis=1)[:, None]
    return t, np.cross(normals, t)


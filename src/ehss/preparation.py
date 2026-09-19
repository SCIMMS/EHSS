"""Ordered binary BVH topology and padded sphere bounds."""
import numpy as np
from numba import njit,prange

@njit
def topology(groups):
    nodes = 2*groups-1
    left = np.full(nodes, -1, np.int64); right = left.copy(); parent = left.copy(); leaf = left.copy()
    end = np.empty(nodes, np.int64); depth = np.zeros(nodes, np.int64)
    leaf_node = np.empty(groups, np.int64)
    begin = np.zeros(nodes, np.int64); stop = np.zeros(nodes, np.int64); stop[0] = groups
    for node in range(nodes):
        a, b = begin[node], stop[node]
        end[node] = node+2*(b-a)-1
        if b-a == 1:
            leaf[node] = a; leaf_node[a] = node
        else:
            mid = a+(b-a)//2
            l, r = node+1, node+2*(mid-a)
            left[node], right[node] = l, r
            begin[l], stop[l], begin[r], stop[r] = a, mid, mid, b
            parent[l] = node; parent[r] = node
            depth[l] = depth[node]+1; depth[r] = depth[node]+1
    return left, right, end, parent, leaf, leaf_node, depth


def _leaves(world, radii, changed, leaf_node, offsets, ids, lo, hi, pad):
    for group in prange(len(changed)):
        if changed[group]:
            node = leaf_node[group]
            for c in range(3):
                low, high = np.inf, -np.inf
                for k in range(offsets[group], offsets[group+1]):
                    atom = ids[k]
                    low = min(low, world[atom, c]-radii[atom])
                    high = max(high, world[atom, c]+radii[atom])
                lo[node, c] = low-pad; hi[node, c] = high+pad


@njit
def parents(changed, leaf_node, parent, left, right, lo, hi):
    affected = np.zeros(len(left), dtype=np.bool_)
    for group in range(len(changed)):
        if changed[group]:
            node = leaf_node[group]
            while node >= 0:
                affected[node] = True; node = parent[node]
    for node in range(len(left)-1, -1, -1):
        if affected[node] and left[node] >= 0:
            for c in range(3):
                lo[node, c] = min(lo[left[node], c], lo[right[node], c])
                hi[node, c] = max(hi[left[node], c], hi[right[node], c])
    return affected


leaf_serial=njit(_leaves)

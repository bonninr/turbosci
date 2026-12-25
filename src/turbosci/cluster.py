"""Trees of clusters."""
from __future__ import annotations

import numpy as np
import scipy.cluster.hierarchy._hierarchy_impl as _hierarchy_impl

from . import _core
from ._common import Module, put, trusted

# Points for our own loops. They have the distances twice as a full matrix, so
# there is an end to it as well.
MIN_POINTS = 64
MOST_POINTS = 1 << 13
# Pairs worth the comparison before the first use.
WORTH = 1 << 15

SINGLE = 0


class _Hierarchy(Module):
    def _tree(self, dists, n, method):
        if type(dists) is not np.ndarray or dists.dtype != np.float64 or not dists.flags.c_contiguous or not MIN_POINTS <= n <= MOST_POINTS:
            return None
        if not trusted("tree", self._agrees, dists.size, WORTH):
            return None
        made = np.empty((n - 1, 4))
        return made if _core.cluster_tree(dists, n, method, made) else None

    def _agrees(self):
        r = np.random.default_rng(0)
        n = 150
        for x in (r.random(n * (n - 1) // 2), r.integers(1, 9, n * (n - 1) // 2) * 1.0):
            for method in (0, 1, 2, 5, 6):
                expected = self._original.nn_chain(x, n, method) if method else self._original.mst_single_linkage(x, n)
                made = np.empty((n - 1, 4))
                if not _core.cluster_tree(x, n, method, made) or made.tobytes() != expected.tobytes():
                    return False
        return True

    def nn_chain(self, dists, n, method):
        made = self._tree(dists, n, method)
        return self._original.nn_chain(dists, n, method) if made is None else made

    def mst_single_linkage(self, dists, n):
        made = self._tree(dists, n, SINGLE)
        return self._original.mst_single_linkage(dists, n) if made is None else made


def install():
    put(_hierarchy_impl, "_hierarchy", _Hierarchy(_hierarchy_impl._hierarchy))

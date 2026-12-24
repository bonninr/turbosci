"""Distances between all pairs, and nearest neighbours."""
from __future__ import annotations

from bisect import bisect

import numpy as np
import scipy.spatial
import scipy.spatial.distance as _distance
from turbonum import split, threads

from ._common import patch, plain

# Metrics that look at one pair of rows at a time and take no parameter that
# scipy would work out from all rows.
METRICS = frozenset(
    """euclidean sqeuclidean cityblock chebyshev cosine correlation canberra braycurtis minkowski hamming
    jaccard""".split()
)
# Rows of a pdist block: its distances stay in the cache until they are copied.
BLOCK = 32
# Pairs of rows times columns.
MIN_WORK = 1 << 22
MIN_QUERIES = 1 << 12


def _known(metric, kwargs) -> bool:
    return type(metric) is str and metric.lower() in METRICS and set(kwargs) <= {"p"}


def _cdist(original):
    def wrapper(XA, XB, metric="euclidean", *, out=None, **kwargs):
        if _known(metric, kwargs) and out is None:
            if plain(XA) and plain(XB) and XA.ndim == XB.ndim == 2 and len(XA) * XB.size >= MIN_WORK:
                made = np.empty((len(XA), len(XB)))

                def job(lo, hi):
                    original(XA[lo:hi], XB, metric, out=made[lo:hi], **kwargs)

                if split.pieces(job, split.bounds(len(XA))) is not None:
                    return made
        return original(XA, XB, metric, out=out, **kwargs)

    return wrapper


def _pdist(original, cdist):
    def wrapper(X, metric="euclidean", *, out=None, **kwargs):
        if _known(metric, kwargs) and out is None and plain(X) and X.ndim == 2 and len(X) * X.size // 2 >= MIN_WORK:
            X, n = np.ascontiguousarray(X), len(X)
            made = np.empty(n * (n - 1) // 2)
            # Row i has the distances to rows i + 1 ... n - 1.
            start = [i * (2 * n - i - 1) // 2 for i in range(n + 1)]
            parts = len(split.bounds(n))
            cuts = [0, *(bisect(start, len(made) * t // parts) for t in range(1, parts)), n]

            def job(lo, hi):
                for a in range(lo, hi, BLOCK):
                    b = min(a + BLOCK, hi)
                    found = cdist(X[a:b], X[a:], metric, **kwargs)
                    for i in range(a, b):
                        made[start[i] : start[i + 1]] = found[i - a, i - a + 1 :]

            if split.pieces(job, list(zip(cuts, cuts[1:]))) is not None:
                return made
        return original(X, metric, out=out, **kwargs)

    return wrapper


def _query(original):
    """KDTree queries have a parameter for this; it counts when not given."""

    def wrapper(self, x, *args, **kwargs):
        # query(x, k, eps, p, bound, workers), query_ball_point(x, r, p, eps, workers, ...)
        if len(args) < 4 and "workers" not in kwargs and not split.in_worker():
            if type(x) is np.ndarray and x.ndim > 1 and x.size >= MIN_QUERIES * x.shape[-1]:
                kwargs["workers"] = threads()
        return original(self, x, *args, **kwargs)

    return wrapper


def install():
    pairs = _distance.cdist
    patch(_distance, "cdist", _cdist)
    patch(_distance, "pdist", lambda original: _pdist(original, pairs))
    for name in ("query", "query_ball_point"):
        patch(scipy.spatial.KDTree, name, _query)

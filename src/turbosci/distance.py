"""Distances between all pairs, and nearest neighbours."""
from __future__ import annotations

from bisect import bisect

import numpy as np
import scipy.spatial
import scipy.spatial.distance as _distance
from turbonum import split, threads

from . import _core
from ._common import PARTS, patch, plain, share, spread, trusted

# Metrics that look at one pair of rows at a time and take no parameter that
# scipy would work out from all rows.
METRICS = frozenset(
    """euclidean sqeuclidean cityblock chebyshev cosine correlation canberra braycurtis minkowski hamming
    jaccard""".split()
)
# Of these, the metrics with a loop of our own.
OWN = frozenset("euclidean sqeuclidean cityblock cosine correlation".split())
# Rows of a pdist block: its distances stay in the cache until they are copied.
BLOCK = 32
# Pairs of rows times columns.
MIN_WORK = 1 << 22
MIN_QUERIES = 1 << 12


def _known(metric, kwargs) -> bool:
    return type(metric) is str and metric.lower() in METRICS and set(kwargs) <= {"p"}


def _centred(metric, x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    return x - x.mean(axis=1, keepdims=True) if metric == "correlation" else x


def _own(metric, kwargs, made, *arrays):
    """The job for our own loop, or None: cdist of two arrays, pdist of one."""
    metric = metric.lower()
    if kwargs or metric not in OWN or arrays[0].shape[1] != arrays[-1].shape[1] or not arrays[0].shape[1]:
        return None
    if any(x.dtype.itemsize > 8 for x in arrays) or not trusted(metric, lambda: _agree(metric)):
        return None
    # Which of two NaN a sum passes on, and with it the sign, is up to the compiler.
    if not all(np.isfinite(x).all() for x in arrays):
        return None
    a, b = [*(_centred(metric, x) for x in arrays), None][:2]
    name = "cosine" if metric == "correlation" else metric
    return lambda lo, hi: _core.distances(name, a, b, made, lo, hi)


def _agree(metric) -> bool:
    x = np.random.default_rng(0).normal(size=(41, 27))
    a, b, made = _centred(metric, x[:20]), _centred(metric, x[20:]), np.empty((20, 21))
    _core.distances("cosine" if metric == "correlation" else metric, a, b, made, 0, 20)
    return made.tobytes() == _plain_cdist(x[:20], x[20:], metric).tobytes()


_plain_cdist = _distance.cdist


def _cdist(original):
    def wrapper(XA, XB, metric="euclidean", *, out=None, **kwargs):
        if _known(metric, kwargs) and out is None:
            if plain(XA) and plain(XB) and XA.ndim == XB.ndim == 2 and len(XA) * XB.size >= MIN_WORK:
                made = np.empty((len(XA), len(XB)))
                own = _own(metric, kwargs, made, XA, XB)
                if own is not None:
                    if spread(own, len(XA)) is None:
                        own(0, len(XA))
                    return made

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
            own = _own(metric, kwargs, made, X)
            parts *= PARTS if own else 1
            cuts = [0, *(bisect(start, len(made) * t // parts) for t in range(1, parts)), n]
            if own is not None:
                if share(own, list(zip(cuts, cuts[1:]))) is None:
                    own(0, n)
                return made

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

"""Distances between all pairs, and nearest neighbours."""
from __future__ import annotations

import functools
from bisect import bisect

import numpy as np
import scipy.spatial
import scipy.spatial.distance as _distance
from turbonum import split, threads

from . import _core
from ._common import patch, plain, trusted, undo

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
# The most neighbours of a query in our own grid.
MOST_NEAR = 32


def _known(metric, kwargs) -> bool:
    return type(metric) is str and metric.lower() in METRICS and set(kwargs) <= {"p"}


def _centred(metric, x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    return x - x.mean(axis=1, keepdims=True) if metric == "correlation" else x


def _own(metric, kwargs, made, *arrays) -> bool:
    """Our own loop on all cores, if it is one for this: cdist of two arrays,
    pdist of one."""
    metric = metric.lower()
    if kwargs or metric not in OWN or arrays[0].shape[1] != arrays[-1].shape[1] or not arrays[0].shape[1]:
        return False
    if any(x.dtype.itemsize > 8 for x in arrays) or not trusted(metric, lambda: _agree(metric)):
        return False
    # Which of two NaN a sum passes on, and with it the sign, is up to the compiler.
    if not all(np.isfinite(x).all() for x in arrays):
        return False
    a, b = [*(_centred(metric, x) for x in arrays), None][:2]
    _core.distances("cosine" if metric == "correlation" else metric, a, b, made)
    return True


def _agree(metric) -> bool:
    x = np.random.default_rng(0).normal(size=(41, 27))
    a, b, made = _centred(metric, x[:20]), _centred(metric, x[20:]), np.empty((20, 21))
    _core.distances("cosine" if metric == "correlation" else metric, a, b, made)
    return made.tobytes() == _plain_cdist(x[:20], x[20:], metric).tobytes()


_plain_cdist = _distance.cdist


def _cdist(original):
    def wrapper(XA, XB, metric="euclidean", *, out=None, **kwargs):
        if _known(metric, kwargs) and out is None:
            if plain(XA) and plain(XB) and XA.ndim == XB.ndim == 2 and len(XA) * XB.size >= MIN_WORK:
                made = np.empty((len(XA), len(XB)))
                if _own(metric, kwargs, made, XA, XB):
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
            if _own(metric, kwargs, made, X):
                return made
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


def _near(tree, x, least):
    """The rows of x for our own grid of cells, or None."""
    if type(x) is not np.ndarray or not plain(x) or x.dtype.itemsize > 8 or x.ndim < 2 or split.in_worker():
        return None
    count = x.size // max(x.shape[-1], 1)
    if x.shape[-1] != tree.m or tree.m not in (2, 3) or count < MIN_QUERIES or tree.n > least * count or tree.boxsize is not None:
        return None
    x = np.ascontiguousarray(x, dtype=np.float64).reshape(-1, tree.m)
    return x if np.isfinite(x).all() else None


def nearest(tree, query, x, k=1, eps=0, p=2, distance_upper_bound=np.inf, workers=1):
    """tree.query, of which `query` is the original, or None."""
    if type(k) is not int or not 1 <= k <= MOST_NEAR or eps != 0 or p != 2 or distance_upper_bound != np.inf or workers == 0:
        return None
    rows = _near(tree, x, 8)
    if rows is None:
        return None
    distance, index = np.empty((len(rows), k)), np.empty((len(rows), k), np.intp)
    left = _core.near_nearest(tree.data, rows, k, distance, index)
    if left is None:
        return None
    if left.size:
        found = query(rows[left], k)
        distance[left], index[left] = (part.reshape(-1, k) for part in found)
    shape = x.shape[:-1] if k == 1 else (*x.shape[:-1], k)
    return distance.reshape(shape), index.reshape(shape)


def _within(tree, query, x, r, p=2.0, eps=0, workers=1, return_sorted=None, return_length=False):
    """tree.query_ball_point in the same way."""
    if p != 2 or eps != 0 or workers == 0 or not (return_sorted is None or return_sorted is True) or type(return_length) is not bool:
        return None
    rows = _near(tree, x, 16)
    r = np.asarray(r)
    if rows is None or not plain(r) or r.dtype.itemsize > 8 or r.ndim >= x.ndim:
        return None
    r = np.ascontiguousarray(np.broadcast_to(r, x.shape[:-1]), dtype=np.float64).reshape(-1)
    made = np.empty(len(rows), np.intp if return_length else object)
    left = _core.near_within(tree.data, rows, r, made)
    if left is None:
        return None
    if left.size:
        made[left] = query(rows[left], r[left], return_length=return_length)
    return made.reshape(x.shape[:-1])


def _near_agrees(tree_type) -> bool:
    r = np.random.default_rng(0)
    for d in (2, 3):
        tree, x = tree_type(r.random((1500, d))), r.random((400, d))
        for k in (1, 5):
            made = np.empty((len(x), k)), np.empty((len(x), k), np.intp)
            left = _core.near_nearest(tree.data, x, k, *made)
            if left is None or len(left) > len(x) // 2:
                return False
            some = np.delete(np.arange(len(x)), left)
            if any(a.reshape(-1, k)[some].tobytes() != b[some].tobytes() for a, b in zip(_PLAIN["query"](tree, x, k), made)):
                return False
        found = np.empty(len(x), object)
        left = _core.near_within(tree.data, x, np.full(len(x), 0.1), found)
        if left is None or any(a != b for i, (a, b) in enumerate(zip(_PLAIN["query_ball_point"](tree, x, 0.1).tolist(), found)) if i not in left):
            return False
    return True


_plain_tree = scipy.spatial.cKDTree
_PLAIN = {name: getattr(_plain_tree, name) for name in ("query", "query_ball_point")}


def _overflows(tree, x, r=None, p=2.0, *_, **__) -> bool:
    """Whether query_ball_point may raise. In a thread of scipy's own the
    exception would be lost."""
    if p == np.inf:
        return False
    with np.errstate(all="ignore"):
        extent = np.maximum(tree.maxes.max(), x.max()) - np.minimum(tree.mins.min(), x.min())
        return not np.isfinite(2.0 * tree.m * np.float64(extent) ** p)


def _query(own, raises=lambda *args, **kwargs: False, tree_type=scipy.spatial.KDTree):
    """Queries of a KDTree or cKDTree in a grid of cells. The others have a
    parameter for the number of threads; it counts when not given."""

    def make(original):
        def wrapper(self, x, *args, **kwargs):
            if type(x) is not np.ndarray or x.ndim < 2 or x.size < MIN_QUERIES * x.shape[-1] or split.in_worker():
                return original(self, x, *args, **kwargs)
            if tree_type is _plain_tree and type(self) is not _plain_tree:  # a KDTree, which has been here before
                return original(self, x, *args, **kwargs)
            try:
                if type(self) is tree_type and trusted("tree", lambda: _near_agrees(_plain_tree), len(x), 2 * MIN_QUERIES):
                    found = own(self, functools.partial(original, self), x, *args, **kwargs)
                    if found is not None:
                        return found
                # query(x, k, eps, p, bound, workers), query_ball_point(x, r, p, eps, workers, ...)
                if len(args) < 4 and "workers" not in kwargs and not raises(self, x, *args, **kwargs):
                    return original(self, x, *args, **kwargs, workers=threads())
            except (TypeError, ValueError, RuntimeError):
                pass  # scipy says what is wrong, or needs no more threads
            return original(self, x, *args, **kwargs)

        return wrapper

    return make


def _put_method(name, make):
    """A method of cKDTree, a type of C code."""
    original = _PLAIN[name]
    _core.put_method(_plain_tree, name, functools.wraps(original)(make(original)))
    undo.append(lambda: _core.put_method(_plain_tree, name, original))


def install():
    pairs = _distance.cdist
    patch(_distance, "cdist", _cdist)
    patch(_distance, "pdist", lambda original: _pdist(original, pairs))
    patch(scipy.spatial.KDTree, "query", _query(nearest))
    patch(scipy.spatial.KDTree, "query_ball_point", _query(_within, _overflows))
    _put_method("query", _query(nearest, tree_type=_plain_tree))
    _put_method("query_ball_point", _query(_within, _overflows, _plain_tree))

"""Distances between all pairs, and nearest neighbours."""
from __future__ import annotations

import functools
import math
from bisect import bisect

import numpy as np
import scipy.spatial
import scipy.spatial.distance as _distance
from turbonum import split, threads

from . import _core
from ._common import X86, patch, plain, trusted, undo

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
# Pairs of points for our own way through two trees, and the most axes there.
MIN_PAIRS = 1 << 20
MOST_AXES = 8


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
        tree, x = tree_type(r.random((600, d))), r.random((150, d))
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
_PLAIN = {name: getattr(_plain_tree, name) for name in ("query", "query_ball_point", "count_neighbors", "query_pairs")}


def _state(tree):
    """The nodes of a tree, its points, their order and its bounds."""
    nodes, points, _, _, _, high, low, order, *_ = _plain_tree.__getstate__(tree)
    return nodes.tobytes(), points, order, low, high


def _is_open(tree) -> bool:
    return isinstance(tree, _plain_tree) and tree.boxsize is None and 1 <= tree.m <= MOST_AXES and tree.n > 0


def _counted(a, b, r, cumulative):
    """How many pairs are within each distance, or None."""
    asked = np.array(r, ndmin=1, dtype=np.float64)
    if asked.ndim > 1 or not asked.size or not (asked >= 0).all() or not cumulative and (asked[1:] < asked[:-1]).any():
        return None
    each, first, back = np.unique(asked, return_index=True, return_inverse=True)
    squares = np.array([v if v == np.inf else math.pow(v, 2.0) for v in each.tolist()])
    counts = np.empty(each.size + 1, np.intp)
    state = _state(a)
    if not np.isfinite(squares[each < np.inf]).all() or not _core.count_pairs(state, state if b is a else _state(b), squares, cumulative, counts):
        return None
    made = np.zeros(back.shape, np.intp)
    if cumulative:
        made[...] = counts[back]
    else:
        made[first] = counts[back][first]
    return made if np.ndim(r) else int(made[0])


def _pairs_agree() -> bool:
    if not X86:
        return False
    r = np.random.default_rng(0)
    for d in (2, 3, 5):
        x, y = r.random((500, d)), r.integers(0, 6, (300, d)) / 5
        a, b = _plain_tree(x), _plain_tree(y, leafsize=5)
        for cumulative in (True, False):
            far = [0.1, 0.2, 0.2, 0.6]
            if _counted(a, b, far, cumulative).tobytes() != _PLAIN["count_neighbors"](a, b, far, cumulative=cumulative).tobytes():
                return False
        for tree in (a, b):
            made = _core.list_pairs(_state(tree), 0.2)
            if made is None or made.tobytes() != _PLAIN["query_pairs"](tree, 0.2, output_type="ndarray").tobytes():
                return False
    return True


def _count_neighbors(original):
    def wrapper(self, other, r, p=2.0, weights=None, cumulative=True):
        if weights is None and p == 2 and type(cumulative) is bool and _is_open(self) and _is_open(other) and self.m == other.m and self.n * other.n >= MIN_PAIRS:
            if trusted("pairs", _pairs_agree):
                found = _counted(self, other, r, cumulative)
                if found is not None:
                    return found
        return original(self, other, r, p, weights, cumulative)

    return wrapper


def _query_pairs(original):
    def wrapper(self, r, p=2.0, eps=0, output_type="set"):
        if p == 2 and eps == 0 and type(output_type) is str and output_type in ("set", "ndarray") and _is_open(self) and self.n**2 >= MIN_PAIRS:
            if isinstance(r, (int, float)) and 0 <= r < 1e150 and trusted("pairs", _pairs_agree):
                found = _core.list_pairs(_state(self), float(r))
                if found is not None:
                    return found if output_type == "ndarray" else set(zip(*found.T.tolist(), strict=True)) if len(found) else set()
        return original(self, r, p, eps, output_type)

    return wrapper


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
    _put_method("count_neighbors", _count_neighbors)
    _put_method("query_pairs", _query_pairs)

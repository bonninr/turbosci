"""Sparse matrices, what is solved with them, and graphs."""
from __future__ import annotations

import numpy as np
import scipy.sparse
import scipy.sparse._compressed as _compressed
import scipy.sparse._coo as _coo
import scipy.sparse._csc as _csc
import scipy.sparse._csr as _csr
import scipy.sparse._sparsetools as _sparsetools
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as _linalg
import scipy.sparse.linalg._isolve as _isolve
from scipy.sparse.linalg._interface import MatrixLinearOperator
from scipy.sparse.linalg._isolve.iterative import _get_atol_rtol, make_system

from . import _core
from ._common import Module, patch, put, trusted

# Numbers worth our own loops, and the comparison before their first use.
MIN_NUMBERS = 1 << 14
WORTH = 1 << 16


def _small():
    """Matrices by rows: with sorted indices, and with equal ones and none."""
    r = np.random.default_rng(0)
    made = []
    for n in (60_000, 50_000):
        row, column = np.sort(r.integers(0, 900, n)), r.integers(0, 700, n)
        start = np.searchsorted(row, np.arange(901)).astype(np.int32)
        made.append((start, column.astype(np.int32), r.normal(size=n)))
    first = _compressed._cs_matrix.sorted_indices(scipy.sparse.csr_array(made[0][::-1], shape=(900, 700)))
    first.sum_duplicates()
    return (first.indptr, first.indices, first.data), made[1]


def _alike(name, run) -> bool:
    """run(function) with ours and scipy's."""

    def same():
        a, b = (run(function) for function in (getattr(_sparsetools, name), _OWN[name]))
        return all(x.tobytes() == y.tobytes() for x, y in zip(a, b, strict=True))

    return trusted(name, same)


def _try_times(function, by_rows, many=()):
    r = np.random.default_rng(1)
    made = []
    for start, index, value in _small():
        shape = (900, 700) if by_rows else (700, 900)
        x, y = r.normal(size=shape[1] * (many or (1,))[0]), np.zeros(shape[0] * (many or (1,))[0])
        if function(*shape, *many, start, index, value, x, y) is False:
            y[:] = np.nan
        made.append(y)
    return made


def _try_turn(function):
    made = []
    for start, index, value in _small():
        out = np.zeros(701, np.int32), np.zeros_like(index), np.zeros_like(value)
        function(900, 700, start, index, value, *out)
        made += out
    return made


def _try_rows(function):
    r = np.random.default_rng(2)
    row, column, value = r.integers(0, 700, 60_000).astype(np.int32), r.integers(0, 900, 60_000).astype(np.int32), r.normal(size=60_000)
    out = np.zeros(701, np.int32), np.zeros_like(column), np.zeros_like(value)
    function(700, 900, len(row), row, column, value, *out)
    return out


def _try_product(function):
    made = []
    own = function is not _sparsetools.csr_matmat
    for start, index, value in _small():
        turned = np.zeros(701, np.int32), np.zeros_like(index), np.zeros_like(value)
        _sparsetools.csr_tocsc(900, 700, start, index, value, *turned)
        n = (_core.product_size if own else _sparsetools.csr_matmat_maxnnz)(900, 900, start, index, turned[0], turned[1])
        out = np.zeros(901, np.int32), np.zeros(max(n, 0), np.int32), np.zeros(max(n, 0))
        function(900, 900, start, index, value, *turned, *out)
        made += out
    return made


def _try_combined(function):
    first, _ = _small()
    n = len(first[1])
    other = first[0], first[1], np.where(np.arange(n) % 3, first[2], -first[2])
    out = np.zeros(901, np.int32), np.zeros(2 * n, np.int32), np.zeros(2 * n)
    function(900, 700, *first, *other, *out)
    return out


def _try_sort(function):
    made = []
    for start, index, value in _small():
        index, value = index.copy(), value.copy()
        function(900, start, index, value)
        made += index, value
    return made


def _try_dense(function):
    start, index, value = _small()[1]
    out = np.zeros((900, 700))
    function(900, 700, start, index, value, out)
    return (out,)


# Our own functions by the names of scipy's, and how both are compared.
_OWN = {
    "csr_matvec": _core.csr_times,
    "csc_matvec": _core.csc_times,
    "csr_matvecs": _core.csr_times_many,
    "csr_tocsc": _core.csr_turned,
    "coo_tocsr": _core.coo_by_rows,
    "csr_matmat": _core.sparse_product,
    "csr_plus_csr": lambda rows, columns, *arrays: _core.sparse_combined("plus", rows, *arrays),
    "csr_minus_csr": lambda rows, columns, *arrays: _core.sparse_combined("minus", rows, *arrays),
    "csr_elmul_csr": lambda rows, columns, *arrays: _core.sparse_combined("elmul", rows, *arrays),
    "csr_sort_indices": _core.sort_rows,
    "csr_todense": _core.to_dense,
}
_TRIES = {
    "csr_matvec": lambda f: _try_times(f, True),
    "csc_matvec": lambda f: _try_times(f, False),
    "csr_matvecs": lambda f: _try_times(f, True, (3,)),
    "csr_tocsc": _try_turn,
    "coo_tocsr": _try_rows,
    "csr_matmat": _try_product,
    "csr_plus_csr": _try_combined,
    "csr_minus_csr": _try_combined,
    "csr_elmul_csr": _try_combined,
    "csr_sort_indices": _try_sort,
    "csr_todense": _try_dense,
}


def _function(name):
    """A function of _sparsetools that is ours where it pays."""
    original, own, run = getattr(_sparsetools, name), _OWN[name], _TRIES[name]
    # A few rows may still meet many of the other matrix.
    other = 7 if name == "csr_matmat" else 0
    values = -1 if name == "csr_sort_indices" else 5 if name in ("csr_matvecs", "coo_tocsr") else 4

    def function(*args):
        if (args[values].size >= MIN_NUMBERS or other and args[other].size >= MIN_NUMBERS) and _alike(name, run) and own(*args):
            return None
        return original(*args)

    return function


def _product_size(rows, columns, *arrays):
    """How many numbers a product may have; where our own product is to follow,
    it needs the numbers of the rows from here."""
    if arrays[1].size + arrays[3].size >= MIN_NUMBERS and _alike("csr_matmat", _try_product):
        found = _core.product_size(rows, columns, *arrays)
        if found >= 0:
            return found
    return _sparsetools.csr_matmat_maxnnz(rows, columns, *arrays)


class _Tools(Module):
    """_sparsetools where its functions are asked for by name."""


def _is_real(a) -> bool:
    return scipy.sparse.issparse(a) and a.format in ("csr", "csc") and a.ndim == 2 and a.dtype == np.float64 and a.nnz >= MIN_NUMBERS


class _Both(MatrixLinearOperator):
    """A matrix by rows, and its transpose by rows as well."""

    def __init__(self, a):
        super().__init__(a.tocsr())
        self._turned = MatrixLinearOperator(a.T.tocsr())

    def _adjoint(self):
        return self._turned


def _svds(original):
    def wrapper(A, *args, **kwargs):
        if _is_real(A) and _alike("csr_matvec", _TRIES["csr_matvec"]):
            A = _Both(A)
        return original(A, *args, **kwargs)

    return wrapper


def _cg(original):
    """Conjugate gradients: scipy's steps, the sums over the vectors and the
    product with the matrix in our own loops, the products of vectors BLAS's."""

    def wrapper(A, b, x0=None, *, rtol=1e-5, atol=0.0, maxiter=None, M=None, callback=None):
        usual = _is_real(A) and A.format == "csr" and M is None and callback is None and type(b) is np.ndarray and b.dtype == np.float64
        if not usual or x0 is not None and type(x0) is not np.ndarray or type(maxiter) not in (int, type(None)) or not _alike("csr_matvec", _TRIES["csr_matvec"]):
            return original(A, b, x0, rtol=rtol, atol=atol, maxiter=maxiter, M=M, callback=callback)
        operator, _, x, b = make_system(A, M, x0, b)
        if x.dtype != np.float64 or b.dtype != np.float64:
            return original(A, b, x0, rtol=rtol, atol=atol, maxiter=maxiter)
        size = np.linalg.norm(b)
        atol, _ = _get_atol_rtol("cg", size, atol, rtol)
        if size == 0:
            return b, 0
        maxiter = len(b) * 10 if maxiter is None else maxiter
        start, index, value = A.indptr, A.indices, A.data
        r = np.array(b - operator.matvec(x) if x.any() else b, order="C")
        x = np.ascontiguousarray(x)
        p, q, before = np.empty_like(r), np.empty_like(r), None
        for step in range(maxiter):
            now = r.dot(r)
            if np.sqrt(now) < atol:
                return x, 0
            if not _core.cg_direction(start, index, value, r, now / before if step else 0.0, not step, p, q):
                raise RuntimeError("turbosci: not a matrix by rows")
            _core.cg_move(now / p.dot(q), p, q, x, r)
            before = now
        return x, maxiter

    return wrapper


def _edges(graph):
    """n, whether by rows, and the arrays of the edges in any direction."""
    if graph.format == "coo":
        return graph.shape[0], False, *map(np.ascontiguousarray, graph.coords)
    return graph.shape[0], True, graph.indptr, graph.indices


def _components(original):
    def agrees():
        r = np.random.default_rng(0)
        for form in ("csr", "coo", "csc"):
            graph = scipy.sparse.coo_array((np.ones(700), r.integers(0, 1000, (2, 700))), shape=(1000, 1000)).asformat(form)
            label = np.empty(1000, np.int32)
            count, expected = original(graph, False)
            if _core.components(*_edges(graph), label) != count or label.tobytes() != expected.tobytes():
                return False
        return True

    def wrapper(csgraph, directed=True, connection="weak", return_labels=True):
        weak = type(connection) is str and (connection == "weak" or connection == "strong" and directed is False)
        if weak and scipy.sparse.issparse(csgraph) and csgraph.format in ("csr", "coo", "csc") and csgraph.ndim == 2 and csgraph.shape[0] == csgraph.shape[1]:
            if csgraph.nnz >= MIN_NUMBERS and csgraph.dtype.kind in "biuf" and trusted("components", agrees):
                label = np.empty(csgraph.shape[0], np.int32)
                count = _core.components(*_edges(csgraph), label)
                if count >= 0:
                    return (count, label) if return_labels else count
        return original(csgraph, directed, connection, return_labels)

    return wrapper


def _shortest(graph, indices, unweighted, limit):
    """Rows of lengths of the shortest ways, or None."""
    n, rows = graph.shape[0], np.array(indices)
    if rows.dtype.kind not in "iu" or not rows.size:
        return None
    value = graph.data.astype(np.float64, copy=False)
    if not value.min(initial=0.0) >= 0 or np.isnan(value).any():
        return None
    from_ = np.where(rows.reshape(-1) < 0, rows.reshape(-1) + n, rows.reshape(-1))
    if not ((from_ >= 0) & (from_ < n)).all() or max(n, graph.indices.size) >= 1 << 31:
        return None
    made = np.empty((len(from_), n))
    start, index = (np.ascontiguousarray(x, np.int32) for x in (graph.indptr, graph.indices))
    done = _core.shortest(start, index, None if unweighted else np.ascontiguousarray(value), np.ascontiguousarray(from_, np.int32), float(limit), made)
    return made.reshape(*rows.shape, n) if done else None


def _dijkstra(original):
    def agrees():
        r = np.random.default_rng(0)
        graph = scipy.sparse.csr_array((r.random(5000) * r.integers(0, 2, 5000), r.integers(0, 1500, (2, 5000))), shape=(1500, 1500))
        return all(
            original(graph, indices=[3, -1], unweighted=plain, limit=limit).tobytes() == _shortest(graph, [3, -1], plain, limit).tobytes()
            for plain in (False, True) for limit in (np.inf, 0.4, 3)
        )

    def wrapper(csgraph, directed=True, indices=None, return_predecessors=False, unweighted=False, limit=np.inf, min_only=False):
        if directed is True and return_predecessors is False and min_only is False and type(unweighted) is bool and isinstance(limit, (int, float)) and limit >= 0:
            if scipy.sparse.issparse(csgraph) and csgraph.format == "csr" and csgraph.shape[0] == csgraph.shape[1] and csgraph.nnz >= MIN_NUMBERS // 8 and csgraph.dtype.kind in "biuf":
                if trusted("shortest", agrees):
                    found = _shortest(csgraph, np.arange(csgraph.shape[0]) if indices is None else indices, unweighted, limit)
                    if found is not None:
                        return found
        return original(csgraph, directed, indices, return_predecessors, unweighted, limit, min_only)

    return wrapper


def install():
    tools = _Tools(_sparsetools)
    for name in _OWN:
        function = _function(name)
        setattr(tools, name, function)
        for module in (_compressed, _coo, _csc, _csr):
            if getattr(module, name, None) is getattr(_sparsetools, name):
                put(module, name, function)
    put(_compressed, "csr_matmat_maxnnz", _product_size)
    put(_compressed, "_sparsetools", tools)
    patch(_linalg, "svds", _svds)
    patch(_linalg, "cg", _cg)
    patch(csgraph, "connected_components", _components)
    patch(csgraph, "dijkstra", _dijkstra)

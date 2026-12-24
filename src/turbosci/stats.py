"""Ranks over rows, and density estimates."""
from __future__ import annotations

import numpy as np
import scipy.stats
import scipy.stats._correlation as _correlation
import scipy.stats._kde as _kde
import scipy.stats._mannwhitneyu as _mannwhitneyu
import scipy.stats._stats_py as _stats_py
import scipy.stats._wilcoxon as _wilcoxon
from scipy.linalg import solve_triangular
from scipy.linalg.blas import dtrsm
from turbonum import split

from . import _core
from ._common import MIN_ITEMS, join, other_axis, patch, plain, put, rows, spread, trusted

MIN_PAIRS = 1 << 18
SOLVES = 1 << 8


def _rankdata(original):
    def wrapper(a, method="average", *, axis=None, nan_policy="propagate"):
        other = other_axis(a, axis)
        if other is not None:
            along = axis % a.ndim
            found = rows(lambda part: original(part, method, axis=along, nan_policy=nan_policy), a, other)
            if found is not None:
                return found
        return original(a, method, axis=axis, nan_policy=nan_policy)

    return wrapper


def _ranks(original):
    """What the rank tests call: ranks along the last axis, the sorted values
    and the ties, some of them None."""

    def wrapper(x, method, *args, **kwargs):
        other = other_axis(x, -1)
        if other is not None and x.flags.c_contiguous:
            head = (slice(None),) * other
            found = split.pieces(
                lambda lo, hi: original(x[(*head, slice(lo, hi))], method, *args, **kwargs), split.bounds(x.shape[other])
            )
            if found is not None:
                return tuple(None if parts[0] is None else join(parts, other) for parts in zip(*found))
        return original(x, method, *args, **kwargs)

    return wrapper


def _density(points, values, xi, cholesky):
    """The estimate with our own loop. The triangular solves are scipy's.

    BLAS does it on threads that then stay busy, waiting for more work, for
    longer than all of this takes. Small parts it solves on the spot. From
    three dimensions on it gives other last bits for other counts."""

    def solved(x):
        if x.shape[1] > 2 or not np.isfinite(x).all():
            return np.ascontiguousarray(solve_triangular(cholesky, x.T, lower=True).T)
        return np.concatenate([dtrsm(1.0, cholesky, x[i : i + SOLVES].T, lower=1).T for i in range(0, len(x), SOLVES)])

    points, places = solved(points), solved(xi)
    norm = (2 * np.pi) ** (-points.shape[1] / 2.0)
    for scale in np.diagonal(cholesky).tolist():
        norm /= scale
    made, values = np.empty(len(xi)), np.ascontiguousarray(values)

    def job(lo, hi):
        _core.density(points, values, places, norm, made, lo, hi)

    if spread(job, len(xi), 64) is None:
        job(0, len(xi))
    return made[:, None]


def _agree(function) -> bool:
    r = np.random.default_rng(0)
    points, values, xi, cholesky = r.normal(size=(64, 2)), r.random((64, 1)), r.normal(size=(99, 2)) * 4, np.array([[0.7, 0.0], [0.2, 0.4]])
    return function(points, values, xi, cholesky, np.dtype(float)).tobytes() == _density(points, values, xi, cholesky).tobytes()


class _Estimate:
    """gaussian_kernel_estimate[type](points, values, xi, cholesky, dtype):
    every row of xi for itself. They go through a triangular solve first,
    where BLAS gives other last bits for other row counts from 3 dimensions."""

    def __init__(self, original, own):
        self._original, self._own = original, own

    def __getitem__(self, spec):
        function = self._original[spec]

        def estimate(points, values, xi, *after):
            alike = [points, values, xi, after[0]] if len(after) == 2 else [None]
            if self._own and all(plain(x) and x.ndim == 2 and x.dtype == np.float64 for x in alike) and after[1] == np.float64:
                if values.shape[1] == 1 and xi.shape[1] == points.shape[1] and len(points) * len(xi) >= MIN_PAIRS:
                    if trusted("density", lambda: _agree(function)):
                        return _density(points, values, xi, after[0])
            if plain(xi) and xi.ndim == 2 and xi.shape[1] <= 2 and len(points) * len(xi) >= MIN_PAIRS:
                found = split.pieces(lambda lo, hi: function(points, values, xi[lo:hi], *after), split.bounds(len(xi), len(xi) // 16))
                if found is not None:
                    return np.concatenate(found)
            return function(points, values, xi, *after)

        return estimate


def install():
    patch(scipy.stats, "rankdata", _rankdata)
    patch(_stats_py, "_rankdata", _ranks)
    for module in (_correlation, _mannwhitneyu, _wilcoxon):
        put(module, "_rankdata", _stats_py._rankdata)
    for name in ("gaussian_kernel_estimate", "gaussian_kernel_estimate_log"):
        put(_kde, name, _Estimate(getattr(_kde, name), name == "gaussian_kernel_estimate"))

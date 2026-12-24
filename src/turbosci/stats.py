"""Ranks over rows, and density estimates."""
from __future__ import annotations

import numpy as np
import scipy.stats
import scipy.stats._correlation as _correlation
import scipy.stats._kde as _kde
import scipy.stats._mannwhitneyu as _mannwhitneyu
import scipy.stats._stats_py as _stats_py
import scipy.stats._wilcoxon as _wilcoxon
from turbonum import split

from ._common import MIN_ITEMS, join, other_axis, patch, plain, put

MIN_PAIRS = 1 << 18


def _rankdata(original):
    def wrapper(a, method="average", *, axis=None, nan_policy="propagate"):
        other = other_axis(a, axis)
        if other is not None:
            along = axis % a.ndim
            found = split.rows(lambda part: original(part, method, axis=along, nan_policy=nan_policy), a, other)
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


class _Estimate:
    """gaussian_kernel_estimate[type](points, values, xi, cholesky, dtype):
    every row of xi for itself. They go through a triangular solve first,
    where BLAS gives other last bits for other row counts from 3 dimensions."""

    def __init__(self, original):
        self._original = original

    def __getitem__(self, spec):
        function = self._original[spec]

        def estimate(points, values, xi, *after):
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
        put(_kde, name, _Estimate(getattr(_kde, name)))

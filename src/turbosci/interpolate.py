"""Interpolators evaluated at many points."""
from __future__ import annotations

import copy

import numpy as np
import scipy.interpolate
import scipy.spatial
from scipy.interpolate import interp1d
from turbonum import split, threads

from . import _core, distance
from ._common import MIN_ITEMS, patch, plain, trusted

MIN_QUERIES = 1 << 12
MIN_LOOKUPS = 1 << 13
# The most axes of a grid in our own loop.
MOST_AXES = 6


def _straight(self, x_new):
    """interp1d between points in order with our own loop, or None."""
    low, high = np.asarray(self._fill_value_below), np.asarray(self._fill_value_above)
    if x_new.dtype.itemsize > 8 or low.size != 1 or high.size != 1 or not low.dtype.kind in "biuf" or not high.dtype.kind in "biuf":
        return None
    at, value, x = (np.ascontiguousarray(x, dtype=np.float64) for x in (self.x, self.y, x_new))
    made = np.empty(x.shape)
    return made if _core.straight(at, value, x, bool(self.bounds_error), float(low.item()), float(high.item()), made) else None


def _lines_agree(original) -> bool:
    r = np.random.default_rng(0)
    for at in (np.sort(r.random(30)), np.r_[0.0, 0.0, 1e-9, 0.5, 0.5, 1.0]):
        line = interp1d(at, r.normal(size=at.size), bounds_error=False, fill_value=(-7.0, 7.0))
        x = np.r_[r.random(300) * 1.2 - 0.1, at, np.nan]
        if original(line, x).tobytes() != _straight(line, x).tobytes():
            return False
    return True


def _evaluate(original):
    """interp1d from here on in our own loop or in numpy.interp, which works
    without the interpreter lock; the splines keep it."""

    def wrapper(self, x_new):
        if plain(x_new) and x_new.ndim == 1 and x_new.size >= MIN_LOOKUPS:
            if getattr(self, "_call", None) is interp1d._call_linear_np and not self._extrapolate:
                if trusted("straight", lambda: _lines_agree(original)):
                    found = _straight(self, x_new)
                    if found is not None:
                        return found
                found = split.rows(lambda part: original(self, part), x_new) if x_new.size >= MIN_ITEMS else None
                if found is not None:
                    return found
        return original(self, x_new)

    return wrapper


def _on_grid(self, xi):
    """Linear interpolation of plain numbers with our own loop, or None."""
    values, fill = self._values, None if self.bounds_error else self.fill_value
    if type(values) is not np.ndarray or values.dtype != np.float64 or not (values.flags.c_contiguous and values.flags.aligned) or xi.dtype.itemsize > 8:
        return None
    if not values.ndim == len(self._grid) == xi.shape[1] <= MOST_AXES or min(values.shape) < 2:
        return None
    if not isinstance(fill, (int, float, np.floating, type(None))):
        return None
    grid = [np.ascontiguousarray(x, dtype=np.float64) for x in self._grid]
    xi, made = np.ascontiguousarray(xi, dtype=np.float64), np.empty(len(xi))
    # What is left has something for scipy to report.
    return made if _core.linear(values, grid, xi, bool(self.bounds_error), fill, made) else None


def _agree(original) -> bool:
    r = np.random.default_rng(0)
    grid = scipy.interpolate.RegularGridInterpolator([np.sort(r.random(n)) for n in (5, 9, 14)], r.normal(size=(5, 9, 14)), bounds_error=False, fill_value=None)
    xi = r.random((999, 3))
    return original(grid, xi).tobytes() == _on_grid(grid, xi).tobytes()


def _grid(original):
    """Linear interpolation from three dimensions on; others gain too little."""

    def wrapper(self, xi, method=None, *, nu=None):
        chosen = self.method if method is None else method
        if type(chosen) is str and chosen == "linear" and nu is None:
            if plain(xi) and xi.ndim == 2 and xi.shape[1] > 2 and len(xi) >= MIN_QUERIES:
                if trusted("linear", lambda: _agree(original)):
                    found = _on_grid(self, xi)
                    if found is not None:
                        return found
            if plain(xi) and xi.ndim == 2 and xi.shape[1] > 2 and len(xi) >= MIN_ITEMS:
                found = split.rows(lambda part: original(self, part, method), xi)
                if found is not None:
                    return found
        return original(self, xi, method, nu=nu)

    return wrapper


class _Tree:
    """The tree of a nearest neighbour interpolator, with our own grid."""

    def __init__(self, tree):
        self._tree = tree

    def __getattr__(self, name):
        return getattr(self._tree, name)

    def query(self, x, **options):
        if not options and distance.trusted("tree", lambda: distance._near_agrees(type(self._tree))):
            found = distance.nearest(self._tree, self._tree.query, x)
            if found is not None:
                return found
        try:
            return self._tree.query(x, **{"workers": threads(), **options})
        except RuntimeError:  # no more threads to be had
            return self._tree.query(x, **options)


def _nearest(original):
    def wrapper(self, *args, **query_options):
        if "workers" not in query_options and not split.in_worker() and type(getattr(self, "tree", None)) is scipy.spatial.cKDTree:
            if args and all(type(x) is np.ndarray for x in args) and args[0].size >= MIN_QUERIES * self.points.shape[1]:
                self = copy.copy(self)
                self.tree = _Tree(self.tree)
        return original(self, *args, **query_options)

    return wrapper


def install():
    patch(interp1d, "_evaluate", _evaluate)
    patch(scipy.interpolate.RegularGridInterpolator, "__call__", _grid)
    patch(scipy.interpolate.NearestNDInterpolator, "__call__", _nearest)

"""Interpolators evaluated at many points."""
from __future__ import annotations

import numpy as np
import scipy.interpolate
from scipy.interpolate import interp1d
from turbonum import split, threads

from . import _core
from ._common import MIN_ITEMS, patch, plain, spread, trusted

MIN_QUERIES = 1 << 12
# The most axes of a grid in our own loop.
MOST_AXES = 6


def _evaluate(original):
    """interp1d from here on in numpy.interp, which works without the
    interpreter lock; the splines keep it."""

    def wrapper(self, x_new):
        if plain(x_new) and x_new.ndim == 1 and x_new.size >= MIN_ITEMS:
            if getattr(self, "_call", None) is interp1d._call_linear_np:
                found = split.rows(lambda part: original(self, part), x_new)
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

    def inside(lo, hi):
        return _core.linear(values, grid, xi, bool(self.bounds_error), fill, made, lo, hi)

    def job(lo, hi):
        if not inside(lo, hi):
            raise ValueError("a place outside of the grid")

    if spread(job, len(xi), 64, len(xi) // MIN_QUERIES) is None and not inside(0, len(xi)):
        return None  # scipy reports it
    return made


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


def _nearest(original):
    def wrapper(self, *args, **query_options):
        if "workers" not in query_options and not split.in_worker():
            if args and all(type(x) is np.ndarray for x in args) and args[0].size >= MIN_QUERIES * self.points.shape[1]:
                query_options["workers"] = threads()
        return original(self, *args, **query_options)

    return wrapper


def install():
    patch(interp1d, "_evaluate", _evaluate)
    patch(scipy.interpolate.RegularGridInterpolator, "__call__", _grid)
    patch(scipy.interpolate.NearestNDInterpolator, "__call__", _nearest)

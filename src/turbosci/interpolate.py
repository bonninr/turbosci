"""Interpolators evaluated at many points."""
from __future__ import annotations

import numpy as np
import scipy.interpolate
from scipy.interpolate import interp1d
from turbonum import split, threads

from ._common import MIN_ITEMS, patch, plain

MIN_QUERIES = 1 << 12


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


def _grid(original):
    """Linear interpolation from three dimensions on; others gain too little."""

    def wrapper(self, xi, method=None, *, nu=None):
        chosen = self.method if method is None else method
        if type(chosen) is str and chosen == "linear" and nu is None:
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

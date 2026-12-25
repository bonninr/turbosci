"""Least squares: what MINPACK does around the function of the user."""
from __future__ import annotations

import numpy as np
import scipy.optimize._minpack_py as _minpack_py

from . import _core
from ._common import Module, put, trusted

_NUMBERS = (int, float)


def _is_plain(x) -> bool:
    return type(x) is np.ndarray and x.ndim == 1 and x.dtype.char == "d" and x.size > 0 and x.dtype.isnative and x.flags.carray


class _Minpack(Module):
    def _lmdif(self, function, x0, args=(), full_output=0, ftol=1.49012e-8, xtol=1.49012e-8, gtol=0.0, maxfev=-10, epsfcn=0.0, factor=1.0e2, diag=None):
        original = self._original._lmdif
        rest = full_output, ftol, xtol, gtol, maxfev, epsfcn, factor, diag
        if not _is_plain(x0) or type(args) is not tuple or diag is not None or isinstance(function, tuple) or not callable(function):
            return original(function, x0, args, *rest)
        if type(maxfev) is not int or abs(maxfev) >> 31 or not all(isinstance(v, _NUMBERS) for v in (ftol, xtol, gtol, epsfcn, factor)):
            return original(function, x0, args, *rest)
        if not trusted("least squares", self._agrees):
            return original(function, x0, args, *rest)
        first = function(x0[:], *args)
        if not _core.is_line(first):
            made = [first]
            del first

            def again(*x):  # called once already
                return made.pop() if made else function(*x)

            return original(again, x0, args, *rest)
        count, columns, order, turned, info = _core.least_squares(function, x0, args, first, ftol, xtol, gtol, maxfev, epsfcn, factor, self._original.error)
        return (x0, {"fvec": first, "nfev": count, "fjac": columns, "ipvt": order, "qtf": turned}, info) if full_output else (x0, info)

    def _agrees(self):
        def bump(x, t, y):
            return x[0] * np.sqrt(1 / (1 + ((t - x[1]) / x[2]) ** 2)) + x[3] * t - y

        for n in (40, 1500):
            t = np.linspace(-5, 5, n)
            y = bump([2, 0.3, 0.7, 0.1], t, 0) + np.random.default_rng(0).normal(0, 0.1, n)
            start, tolerances = np.array([1.0, 0, 1, 0]), (1e-9, 1e-9, 0.0, 200, 0.0, 100)
            x, f = start.copy(), bump(start, t, y)
            made = _core.least_squares(bump, x, (t, y), f, *tolerances, self._original.error)
            x1, found, info = self._original._lmdif(bump, start.copy(), (t, y), 1, *tolerances, None)
            expected = (found["nfev"], found["fjac"], found["ipvt"], found["qtf"], info, found["fvec"], x1)
            if any(np.asarray(a).tobytes() != np.asarray(b).tobytes() for a, b in zip((*made, f, x), expected)):
                return False
        return True


def install():
    put(_minpack_py, "_minpack", _Minpack(_minpack_py._minpack))

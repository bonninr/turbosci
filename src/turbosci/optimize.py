"""Least squares: what MINPACK does around the function of the user."""
from __future__ import annotations

import math

import numpy as np
import scipy.optimize
import scipy.optimize._minpack_py as _minpack_py
from scipy._lib._util import rng_integers
from scipy.optimize._differentialevolution import DifferentialEvolutionSolver as _Solver

from . import _core
from ._common import Module, patch, put, trusted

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


def _assigned(cost, maximize):
    """Rows and columns, or None."""
    turned = cost.shape[1] < cost.shape[0]
    cost = np.ascontiguousarray(cost.T if turned else cost, dtype=np.float64)
    column = np.empty(len(cost), np.int64)
    if not _core.assign(-cost if maximize else cost, column):
        return None
    if turned:
        order = np.argsort(column, kind="stable")
        return column[order], order
    return np.arange(len(cost)), column


def _linear_sum_assignment(original):
    def agrees():
        r = np.random.default_rng(0)
        for shape in ((40, 40), (23, 61), (50, 31)):
            for cost in (r.random(shape), r.integers(0, 6, shape) * 1.0):
                for maximize in (False, True):
                    if any(a.tobytes() != b.tobytes() for a, b in zip(original(cost, maximize), _assigned(cost, maximize), strict=True)):
                        return False
        return True

    def wrapper(cost_matrix, maximize=False):
        if type(cost_matrix) is np.ndarray and cost_matrix.ndim == 2 and cost_matrix.dtype.kind in "iuf" and cost_matrix.itemsize <= 8 and min(cost_matrix.shape) >= 8:
            if type(maximize) is bool and trusted("assignment", agrees, cost_matrix.size, 1 << 12):
                found = _assigned(cost_matrix, maximize)
                if found is not None:
                    return found
        return original(cost_matrix, maximize)

    return wrapper


def _rosen(original):
    def agrees():
        r = np.random.default_rng(0)
        return all(original(x) == _core.rosen(x) for x in (r.normal(size=n) for n in (2, 5, 9, 20, 300)))

    def wrapper(x):
        if type(x) is np.ndarray and x.ndim == 1 and trusted("rosen", agrees):
            found = _core.rosen(x)
            if math.isfinite(found):
                return np.float64(found)
        return original(x)

    return wrapper


def _mutate(original):
    """A trial of the usual strategy for one member: the same draws, in the
    same order, and one step for the numbers."""

    def wrapper(self, candidate):
        population, n = self.population, self.parameter_count
        if type(self) is not _Solver or self.strategy != "best1bin" or type(candidate) is not int or type(population) is not np.ndarray or population.shape[1:] != (n,) or not population.flags.c_contiguous:
            return original(self, candidate)
        rng = self.random_number_generator
        anyhow = rng_integers(rng, n)
        rng.shuffle(self._random_population_index)
        others = self._random_population_index[:6].tolist()
        if candidate in others[:2]:
            others.remove(candidate)
        trial = np.empty(n)
        _core.evolved(population, candidate, others[0], others[1], self.scale, rng.uniform(size=n), self.cross_over_probability, int(anyhow), trial)
        return trial

    return wrapper


def _ensure_constraint(original):
    def wrapper(self, trial):
        if not _core.are_shares(trial):
            original(self, trial)

    return wrapper


def install():
    patch(_Solver, "_mutate", _mutate)
    patch(_Solver, "_ensure_constraint", _ensure_constraint)
    patch(scipy.optimize, "linear_sum_assignment", _linear_sum_assignment)
    patch(scipy.optimize, "rosen", _rosen)
    put(_minpack_py, "_minpack", _Minpack(_minpack_py._minpack))

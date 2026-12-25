"""Initial value problems: what scipy does around the function of the user.
And areas from samples."""
from __future__ import annotations

import weakref

import numpy as np
import scipy.integrate._ivp.base as _base
import scipy.integrate._ivp.rk as _rk
import scipy.integrate._quadrature as _quadrature

from . import _core
from ._common import patch, trusted

# Unknowns from which on numpy's own loops take most of the time.
MOST_UNKNOWNS = 1 << 12

# Samples of a line for our own sum.
MIN_SAMPLES = 1 << 8

_ready = weakref.WeakKeyDictionary()


def _code(function, name):
    """That of a function made inside another one, or None."""
    return next((c for c in function.__code__.co_consts if getattr(c, "co_name", None) == name), None)


def _prepared(solver):
    """The stages of a solver, ready for steps in one call; or None."""
    k, kind = solver.K, type(solver)
    if type(k) is not np.ndarray or k.dtype != np.float64 or not 1 <= solver.n <= MOST_UNKNOWNS:
        return None
    rows = [(k[:s].T.dot, a[:s]) for s, a in enumerate(solver.A[1:], 1)]
    norm, errors = kind._estimate_error_norm, ()
    if norm is _rk.RungeKutta._estimate_error_norm and kind._estimate_error is _rk.RungeKutta._estimate_error:
        errors = solver.E,
    elif norm is _rk.DOP853._estimate_error_norm:
        errors = solver.E5, solver.E3
    return _core.Stages(k, rows, solver.C[1:].tolist(), (k[:-1].T.dot, solver.B), [(k.T.dot, e) for e in errors])


def _step(original):
    def wrapper(self):
        stages = _ready.get(self)
        if stages is None:
            try:
                stages = _prepared(self)
            except (AttributeError, IndexError, TypeError, ValueError):
                pass
            _ready[self] = stages or False
        done = stages.step(self) if stages else None
        if done is None:
            return original(self)
        return (True, None) if done else (False, self.TOO_SMALL_STEP)

    return wrapper


def _between(original):
    def wrapper(self, t):
        made = _core.between(self, t)
        return original(self, t) if made is None else made

    return wrapper


def _basic_simpson(original):
    def own(y, start, stop, x, dx):
        found = _core.simpson(y, x, len(range(start, stop, 2)))
        found = np.float64(found) if x is not None else dx / 3.0 * np.float64(found)
        return found if np.isfinite(found) else None

    def agrees():
        r = np.random.default_rng(0)
        for n in (301, 3001, 60_001):
            y, x = r.normal(size=n), np.cumsum(r.random(n))
            for at in (x, None):
                if original(y, 0, n - 2, at, 0.3, 0, xp=np).tobytes() != own(y, 0, n - 2, at, 0.3).tobytes():
                    return False
        return True

    def wrapper(y, start, stop, x, dx, axis, *, xp):
        if type(y) is np.ndarray and y.ndim == 1 and y.size >= MIN_SAMPLES and y.dtype == np.float64 and start == 0 and trusted("simpson", agrees):
            found = own(y, start, stop, x, dx)
            if found is not None:
                return found
        return original(y, start, stop, x, dx, axis, xp=xp)

    return wrapper


def install():
    patch(_quadrature, "_basic_simpson", _basic_simpson)
    counting, turning = _code(_base.OdeSolver.__init__, "fun"), _code(_base.check_arguments, "fun_wrapped")
    if counting and turning and counting.co_freevars == ("self",) and {"fun", "dtype"} <= set(turning.co_freevars):
        _core.know_wrappers(counting, turning, turning.co_freevars.index("fun"), turning.co_freevars.index("dtype"))
    patch(_rk.RungeKutta, "_step_impl", _step)
    patch(_rk.RkDenseOutput, "_call_impl", _between)

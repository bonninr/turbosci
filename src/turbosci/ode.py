"""Initial value problems: what scipy does around the function of the user."""
from __future__ import annotations

import weakref

import numpy as np
import scipy.integrate._ivp.base as _base
import scipy.integrate._ivp.rk as _rk

from . import _core
from ._common import patch

# Unknowns from which on numpy's own loops take most of the time.
MOST_UNKNOWNS = 1 << 12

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


def install():
    counting, turning = _code(_base.OdeSolver.__init__, "fun"), _code(_base.check_arguments, "fun_wrapped")
    if counting and turning and counting.co_freevars == ("self",) and {"fun", "dtype"} <= set(turning.co_freevars):
        _core.know_wrappers(counting, turning, turning.co_freevars.index("fun"), turning.co_freevars.index("dtype"))
    patch(_rk.RungeKutta, "_step_impl", _step)
    patch(_rk.RkDenseOutput, "_call_impl", _between)

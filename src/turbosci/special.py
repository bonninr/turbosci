"""The ufuncs of scipy.special."""
from __future__ import annotations

import threading

import numpy as np
import scipy.special
import scipy.special._ufuncs as _ufuncs
from turbonum import parallelize, restore

from . import _core
from ._common import patch, put, trusted, undo

SPECIAL = {
    **dict.fromkeys(
        """erf erfc erfinv erfcinv gammaln loggamma gamma psi expit logit log_expit ndtr ndtri log_ndtr j0 j1 y0 y1
        i0 i0e i1 i1e k0 k1 betaln beta xlogy xlog1py entr rel_entr""".split(),
        1 << 13,
    ),
    **dict.fromkeys("gammainc gammaincc gammaincinv betainc betaincinv jv kv".split(), 1 << 11),
}


class _Special:
    """The ufuncs. How they report errors (special.errstate) is kept per
    thread, so while a thread asks for warnings or exceptions they run as
    scipy made them."""

    def __init__(self):
        self.lock = threading.Lock()
        self.strict: set[int] = set()

    def start(self):
        for name, grain in SPECIAL.items():
            ufunc = getattr(scipy.special, name)
            _core.special_start(ufunc)
            parallelize(ufunc, grain)

    def stop(self):
        for name in SPECIAL:
            restore(getattr(scipy.special, name))
            _core.special_stop(getattr(scipy.special, name))

    def watch(self, original):
        def seterr(**kwargs):
            before = original(**kwargs)
            self.look()
            return before

        return seterr

    def look(self):
        actions = scipy.special.geterr()
        strict = any(action != "ignore" for kind, action in actions.items() if kind != "memory")
        with self.lock:
            had = bool(self.strict)
            (self.strict.add if strict else self.strict.discard)(threading.get_ident())
            if bool(self.strict) != had:
                self.stop() if self.strict else self.start()


def _as_rows(x, axis):
    """x as rows to be summed, and the shape of the sums; or None."""
    if type(x) is not np.ndarray or x.dtype != np.float64 or not x.dtype.isnative or x.size < MIN_ROWS or not x.flags.c_contiguous:
        return None
    if axis is None or type(axis) is int and x.ndim == 1 and axis in (0, -1):
        return x.reshape(1, -1), ()
    if type(axis) is int and axis in (-1, x.ndim - 1):
        return x.reshape(-1, x.shape[-1]), x.shape[:-1]
    return None


def _log_sums(x):
    """The logarithms of the sums of exponentials of rows, or None."""
    less, most, count, made = np.empty(x.shape), np.empty((len(x), 1)), np.empty((len(x), 1)), np.empty((len(x), 1))
    if not _core.below_highest(x, less, most, count) or not _core.row_sums(np.exp(less, out=less), count, made):
        return None
    made = np.log1p(made) + np.log(count) + most
    return made if np.isfinite(made).all() else None


def _shares(x):
    less, most = np.empty(x.shape), np.empty((len(x), 1))
    return less if _core.below_highest(x, less, most, None) and _core.rows_by_sum(np.exp(less, out=less)) else None


def _by_rows(name, own):
    """logsumexp and softmax: numpy's exponentials, but one pass over the
    numbers before and after them."""

    def make(original):
        def agrees():
            r = np.random.default_rng(0)
            for n in (3, 7, 9, 40, 1000):
                for x in (r.normal(size=(50, n)) * 9, np.round(r.normal(size=(50, n)))):
                    if original(x, axis=1).tobytes() != own(x).tobytes() or original(x).tobytes() != own(x.reshape(1, -1)).tobytes():
                        return False
            return True

        def wrapper(a, axis=None, **kwargs):
            found = None if kwargs else _as_rows(a, axis)
            if found is not None and np.geterr()["under"] == "ignore" and trusted(name, agrees, a.size, 1 << 13):
                made = own(found[0])
                if made is not None:
                    return made.reshape(found[1])[()] if name == "logsumexp" else made.reshape(a.shape)
            return original(a, axis, **kwargs)

        return wrapper

    return make


# Numbers for our own rows of exponentials.
MIN_ROWS = 1 << 9


def install():
    special = _Special()
    special.start()
    undo.append(special.stop)
    patch(_ufuncs, "seterr", special.watch)
    put(scipy.special, "seterr", _ufuncs.seterr)
    special.look()
    patch(scipy.special, "logsumexp", _by_rows("logsumexp", _log_sums))
    patch(scipy.special, "softmax", _by_rows("softmax", _shares))

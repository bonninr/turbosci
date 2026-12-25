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


def _as_lines(x, axis):
    """x as lines to be summed, whether these are side by side in memory, and
    the shape of the sums; or None."""
    if type(x) is not np.ndarray or x.dtype != np.float64 or not x.dtype.isnative or x.size < MIN_ROWS:
        return None
    last = type(axis) is int and axis in (-1, x.ndim - 1)
    if x.flags.c_contiguous:
        if axis is None or last and x.ndim == 1:
            return x.reshape(1, -1), False, ()
        if last:
            return x.reshape(-1, x.shape[-1]), False, x.shape[:-1]
    if x.ndim == 2 and x.flags.f_contiguous and last:
        return x.T, True, x.shape[:-1]
    return None


def _log_sums(x, side):
    """The logarithms of the sums of exponentials of lines, or None."""
    less, (most, count, made) = np.empty(x.shape), np.empty((3, 1, x.shape[side]))
    if not _core.below_highest(x, side, less, most, count) or not _core.line_sums(np.exp(less, out=less), side, count, made):
        return None
    made = np.log1p(made[0]) + np.log(count[0]) + most[0]
    return made if np.isfinite(made).all() else None


def _shares(x, side):
    less, most = np.empty(x.shape), np.empty((1, x.shape[side]))
    return less if _core.below_highest(x, side, less, most, None) and _core.lines_by_sum(np.exp(less, out=less), side) else None


def _by_lines(name, own):
    """logsumexp and softmax: numpy's exponentials, but one pass over the
    numbers before and after them."""

    def agrees():
        r = np.random.default_rng(0)
        for n in (2, 3, 7, 9, 40, 1000):
            shape = MIN_ROWS // n + 5, n
            for x in (r.normal(size=shape) * 9, np.round(r.normal(size=shape))):
                for y, axis in ((x, 1), (x, None), (np.asfortranarray(x), 1)):
                    if result(y, axis).tobytes() != plain(y, axis).tobytes():
                        return False
        return True

    def result(x, axis):
        found = _as_lines(x, axis)
        made = found and own(*found[:2])
        if made is None:
            return None
        if name == "logsumexp":
            return made.reshape(found[2])[()]
        return made.T if found[1] else made.reshape(x.shape)

    def make(original):
        nonlocal plain
        plain = original

        def wrapper(a, axis=None, **kwargs):
            if not kwargs and type(a) is np.ndarray and a.size >= MIN_ROWS and np.geterr()["under"] == "ignore" and trusted(name, agrees, a.size, 1 << 13):
                found = result(a, axis)
                if found is not None:
                    return found
            return original(a, axis, **kwargs)

        return wrapper

    plain = None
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
    patch(scipy.special, "logsumexp", _by_lines("logsumexp", _log_sums))
    patch(scipy.special, "softmax", _by_lines("softmax", _shares))

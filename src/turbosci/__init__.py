"""turbosci: scipy on all cores, with the same results.

    import turbosci
    turbosci.install()

Programs stay as they are. Each thread runs scipy's own code on a part of the
input that does not depend on the other parts, so the values are the same bit
for bit. Small inputs and everything not listed in `install` go to scipy
untouched.
"""
from __future__ import annotations

import functools
import threading

import numpy as np
import scipy.ndimage._filters as _filters
import scipy.signal
import scipy.spatial.distance as _distance
import scipy.special
import scipy.special._ufuncs as _ufuncs
import scipy.stats
from turbonum import parallelize, restore, set_threads, split, threads

__version__ = "0.1.0"
__all__ = ["install", "installed", "set_threads", "threads", "uninstall"]

MIN_ITEMS = 1 << 16
SPECIAL = {
    **dict.fromkeys(
        """erf erfc erfinv erfcinv gammaln loggamma gamma psi expit logit log_expit ndtr ndtri log_ndtr j0 j1 y0 y1
        i0 i0e i1 i1e k0 k1 betaln beta xlogy xlog1py entr rel_entr""".split(),
        1 << 13,
    ),
    **dict.fromkeys("gammainc gammaincc gammaincinv betainc betaincinv jv kv".split(), 1 << 11),
}
# Metrics that look at one pair of rows at a time and take no parameter that
# scipy would work out from all rows.
METRICS = frozenset(
    """euclidean sqeuclidean cityblock chebyshev cosine correlation canberra braycurtis minkowski hamming
    jaccard""".split()
)

_undo: list = []


def _plain(x) -> bool:
    return type(x) is np.ndarray and x.dtype.kind in "biuf" and x.dtype.isnative


def _patch(module, name, make):
    original = getattr(module, name)
    replacement = functools.wraps(original)(make(original))
    setattr(module, name, replacement)
    _undo.append(lambda: setattr(module, name, original))


# ---------------------------------------------------------------------------
# scipy.special
# ---------------------------------------------------------------------------
class _Special:
    """The ufuncs. How they report errors (special.errstate) is kept per
    thread, so while a thread asks for warnings or exceptions they run as
    scipy made them."""

    def __init__(self):
        self.lock = threading.Lock()
        self.strict: set[int] = set()

    def start(self):
        for name, grain in SPECIAL.items():
            parallelize(getattr(scipy.special, name), grain)

    def stop(self):
        for name in SPECIAL:
            restore(getattr(scipy.special, name))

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


# ---------------------------------------------------------------------------
# scipy.ndimage
# ---------------------------------------------------------------------------
class _Image:
    """Stands for scipy's C module of filters inside ndimage._filters. Its
    functions write into an array they are given."""

    def __init__(self, original):
        self._original = original

    def __getattr__(self, name):
        return getattr(self._original, name)

    def _lines(self, function, input, before, axis, output, after):
        """A filter along the lines of one axis: other axes can be split."""
        if input.ndim > 1 and input.size >= MIN_ITEMS and input.shape == output.shape:
            other = max((i for i in range(input.ndim) if i != axis), key=lambda i: input.shape[i])
            head = (slice(None),) * other

            def job(lo, hi):
                part = (*head, slice(lo, hi))
                function(input[part], *before, axis, output[part], *after)

            # Input and output may be the same memory, and a failed attempt
            # would leave it half done.
            if not np.may_share_memory(input, output) or _finite_job(input, output):
                if split.pieces(job, split.bounds(input.shape[other])) is not None:
                    return None
        return function(input, *before, axis, output, *after)

    def correlate1d(self, input, weights, axis, output, *after):
        return self._lines(self._original.correlate1d, input, (weights,), axis, output, after)

    def uniform_filter1d(self, input, size, axis, output, *after):
        return self._lines(self._original.uniform_filter1d, input, (size,), axis, output, after)

    def min_or_max_filter1d(self, input, size, axis, output, *after):
        return self._lines(self._original.min_or_max_filter1d, input, (size,), axis, output, after)

    def rank_filter(self, input, rank, footprint, output, mode, cval, origins):
        """Rows with those around them that the footprint reaches."""
        function = self._original.rank_filter
        if input.ndim > 1 and input.size >= MIN_ITEMS and _local_mode(mode):
            n, reach = input.shape[0], footprint.shape[0] + 1
            ranges = split.bounds(n, n // (4 * reach))

            def job(lo, hi):
                first, last = max(lo - reach, 0), min(hi + reach, n)
                made = np.empty((last - first, *output.shape[1:]), dtype=output.dtype)
                function(input[first:last], rank, footprint, made, mode, cval, origins)
                output[lo:hi] = made[lo - first : hi - first]

            if not np.may_share_memory(input, output) and split.pieces(job, ranges) is not None:
                return None
        return function(input, rank, footprint, output, mode, cval, origins)


def _finite_job(input, output) -> bool:
    """Whether a filter in place cannot fail half way: the same plain array."""
    return _plain(input) and _plain(output) and input.dtype == output.dtype


_LOCAL = {_filters._ni_support._extend_mode_to_code(m) for m in ("reflect", "constant", "nearest", "mirror")}


def _local_mode(mode) -> bool:
    """Whether rows past the edge come from rows near that edge."""
    return all(m in _LOCAL for m in (mode if isinstance(mode, (list, tuple)) else [mode]))


# ---------------------------------------------------------------------------
# Distances, signals, ranks
# ---------------------------------------------------------------------------
def _cdist(original):
    def wrapper(XA, XB, metric="euclidean", *, out=None, **kwargs):
        if type(metric) is str and metric.lower() in METRICS and out is None and set(kwargs) <= {"p"}:
            if _plain(XA) and _plain(XB) and XA.ndim == XB.ndim == 2 and len(XA) * len(XB) >= MIN_ITEMS:
                made = np.empty((len(XA), len(XB)))

                def job(lo, hi):
                    original(XA[lo:hi], XB, metric, out=made[lo:hi], **kwargs)

                if split.pieces(job, split.bounds(len(XA))) is not None:
                    return made
        return original(XA, XB, metric, out=out, **kwargs)

    return wrapper


def _other_axis(x, axis):
    """The longest axis of a plain array but `axis`; None if not worth it."""
    if not _plain(x) or x.ndim < 2 or x.size < MIN_ITEMS or type(axis) is not int or not -x.ndim <= axis < x.ndim:
        return None
    return max((i for i in range(x.ndim) if i != axis % x.ndim), key=lambda i: x.shape[i])


def _channels(original):
    """lfilter(b, a, x), sosfilt(sos, x) and the like without a state."""
    before = {"lfilter": 2, "filtfilt": 2, "sosfilt": 1, "sosfiltfilt": 1}[original.__name__]

    def wrapper(*args, **kwargs):
        if len(args) in (before + 1, before + 2) and set(kwargs) <= ({"axis"} if len(args) == before + 1 else set()):
            x, axis = args[before], args[before + 1] if len(args) == before + 2 else kwargs.get("axis", -1)
            other = _other_axis(x, axis)
            if other is not None:
                axis %= x.ndim
                found = split.rows(lambda part: original(*args[:before], part, axis=axis), x, other)
                if found is not None:
                    return found
        return original(*args, **kwargs)

    return wrapper


def _rankdata(original):
    def wrapper(a, method="average", *, axis=None, nan_policy="propagate"):
        other = _other_axis(a, axis)
        if other is not None:
            along = axis % a.ndim
            found = split.rows(lambda part: original(part, method, axis=along, nan_policy=nan_policy), a, other)
            if found is not None:
                return found
        return original(a, method, axis=axis, nan_policy=nan_policy)

    return wrapper


# ---------------------------------------------------------------------------
def install() -> None:
    """Speeds up scipy in this process: the functions in SPECIAL, the filters
    of ndimage, cdist with the metrics in METRICS, lfilter, filtfilt, sosfilt
    and sosfiltfilt over channels, and rankdata over rows."""
    if _undo:
        return
    special = _Special()
    special.start()
    _undo.append(special.stop)
    _patch(_ufuncs, "seterr", special.watch)
    scipy.special.seterr, public = _ufuncs.seterr, scipy.special.seterr
    _undo.append(lambda: setattr(scipy.special, "seterr", public))
    special.look()
    image = _filters._nd_image
    _filters._nd_image = _Image(image)
    _undo.append(lambda: setattr(_filters, "_nd_image", image))
    _patch(_distance, "cdist", _cdist)
    for name in ("lfilter", "filtfilt", "sosfilt", "sosfiltfilt"):
        _patch(scipy.signal, name, _channels)
    _patch(scipy.stats, "rankdata", _rankdata)


def uninstall() -> None:
    while _undo:
        _undo.pop()()


def installed() -> bool:
    return bool(_undo)

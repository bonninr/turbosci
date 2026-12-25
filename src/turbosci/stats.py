"""Ranks over rows, and density estimates."""
from __future__ import annotations

import inspect

import numpy as np
import scipy.stats
import scipy.stats._correlation as _correlation
import scipy.stats._kde as _kde
import scipy.stats._ksstats as _ksstats
import scipy.stats._mannwhitneyu as _mannwhitneyu
import scipy.stats._morestats as _morestats
import scipy.stats._resampling as _resampling
import scipy.stats._stats_py as _stats_py
import scipy.stats._wilcoxon as _wilcoxon
from scipy.linalg import solve_triangular
from scipy.linalg.blas import dtrsm
from turbonum import split

from . import _core
from ._common import Module, join, other_axis, patch, plain, put, rows, trusted

MIN_PAIRS = 1 << 18
SOLVES = 1 << 8
MIN_RANKS = 1 << 10
MIN_MOMENTS = 1 << 10
MIN_DRAWS = 1 << 15
MIN_TERMS = 200
WORTH_TERMS = 5000
# Items worth the comparison before the first use of a loop.
WORTH = 1 << 16

_NUMBERS = (int, float, np.integer, np.floating)


def _own_ranks(x, method, return_sorted=False, return_ties=False, xp=None):
    """Ranks along the last axis with our own loop, or None."""
    if type(x) is not np.ndarray or x.dtype.char not in "df" or x.ndim < 2 or x.size < MIN_RANKS or type(method) is not str:
        return None
    if not x.flags.c_contiguous:
        turned = x.swapaxes(-1, -2)
        x = np.empty(x.shape, x.dtype)
        if not _core.lines_apart(turned, x.ndim - 2, x):
            return None
    more = method != "ordinal"
    made = [np.empty(x.shape, x.dtype) if wanted else None for wanted in (True, more, more and return_ties)]
    # Sorted values are there for every method but one, asked for or not.
    return tuple(made) if _core.line_rank(x, method, *made) else None


def _ranks_agree(function) -> bool:
    r = np.random.default_rng(0)
    ties = r.integers(-9, 9, (9, 300)) * 0.5
    for x, methods in ((r.normal(size=(9, 300)), ["average"]), (ties, ["average", "min", "max", "dense", "ordinal"]), (ties.astype("f4"), ["average"])):
        for method in methods:
            for a, b in zip(function(x, method, True, True), _own_ranks(x, method, True, True)):
                if (a is None) != (b is None) or a is not None and (a.dtype != b.dtype or a.tobytes() != b.tobytes()):
                    return False
    return True


def _rankdata(original):
    def wrapper(a, method="average", *, axis=None, nan_policy="propagate"):
        if type(a) is np.ndarray and a.dtype.char in "df" and a.flags.c_contiguous and type(axis) is int and -a.ndim <= axis < a.ndim:
            if a.ndim > 1 and axis % a.ndim >= a.ndim - 2:
                return original(a, method, axis=axis, nan_policy=nan_policy)  # it asks for _rankdata
        other = other_axis(a, axis)
        if other is not None:
            along = axis % a.ndim
            found = rows(lambda part: original(part, method, axis=along, nan_policy=nan_policy), a, other)
            if found is not None:
                return found
        return original(a, method, axis=axis, nan_policy=nan_policy)

    return wrapper


def _ranks(original):
    """What the rank tests call: ranks along the last axis, the sorted values
    and the ties, some of them None."""

    def wrapper(x, method, *args, **kwargs):
        if x.size >= MIN_RANKS and trusted("ranks", lambda: _ranks_agree(original), x.size, WORTH):
            found = _own_ranks(x, method, *args, **kwargs)
            if found is not None:
                return found
        other = other_axis(x, -1)
        if other is not None and x.flags.c_contiguous:
            head = (slice(None),) * other
            found = split.pieces(
                lambda lo, hi: original(x[(*head, slice(lo, hi))], method, *args, **kwargs), split.bounds(x.shape[other])
            )
            if found is not None:
                return tuple(None if parts[0] is None else join(parts, other) for parts in zip(*found))
        return original(x, method, *args, **kwargs)

    return wrapper


def _rank_sums(samples, axis, apart=False):
    """For every row the sums of ranks of the samples, the sum of t^3 - t over
    the ties and how many numbers were ranked; or None. See rank_sums in C++."""
    if type(axis) is not int or not -2 <= axis < 2 or not samples:
        return None
    if not all(type(x) is np.ndarray and x.dtype == np.float64 and x.ndim == 2 for x in samples):
        return None
    n = samples[0].shape[1 - axis % 2]
    made = np.empty((n, 2 if apart else len(samples))), np.empty(n), np.empty(n)
    return made if _core.line_rank_sums(samples, axis % 2, apart, *made) else None


def _sided(alternative) -> bool:
    return type(alternative) is str and alternative in ("two-sided", "less", "greater")


def _mannwhitneyu_sums(x, y, use_continuity=True, alternative="two-sided", axis=0, method="auto"):
    """The test from sums of ranks, with scipy's arithmetic; or None."""
    if type(method) is not str or method not in ("auto", "asymptotic") or type(use_continuity) is not bool or not _sided(alternative):
        return None
    found = _rank_sums([x, y], axis)
    if found is None or min(x.shape[axis], y.shape[axis]) <= 8:  # few numbers have exact p-values
        return None
    n1, n2 = x.shape[axis], y.shape[axis]
    sums, tied, _ = found
    n, u = n1 + n2, sums[:, 0] - n1 * (n1 + 1) / 2
    s = np.sqrt(n1 * n2 / 12 * ((n + 1) - tied / (n * (n - 1))))
    above = u - n1 * n2 / 2
    if use_continuity:
        above -= 0.5 * _wilcoxon._correction_sign(above, alternative, np)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = above / s
    p = np.clip(_stats_py._get_pvalue(z, _stats_py._SimpleNormal(), alternative, xp=np), 0.0, 1.0)
    return _mannwhitneyu.mwu_result_object(u, p, z if method == "asymptotic" else None)


def _wilcoxon_sums(x, y=None, zero_method="wilcox", correction=False, alternative="two-sided", method="auto", *, axis=0):
    if type(method) is not str or method not in ("auto", "asymptotic") or type(correction) is not bool or not _sided(alternative):
        return None
    if type(zero_method) is not str or zero_method != "wilcox" or type(axis) is not int or x.ndim != 2 or not -2 <= axis < 2:
        return None
    if x.shape[axis] <= 50:  # these may have exact p-values
        return None
    if y is not None:
        if type(y) is not np.ndarray or not x.dtype == y.dtype == np.float64 or x.shape != y.shape:
            return None
        x = x - y
    found = _rank_sums([x], axis, True)
    if found is None:
        return None
    sums, tied, count = found
    above, below = sums[:, 0].copy(), sums[:, 1].copy()
    mean = count * (count + 1.0) * 0.25
    se = np.sqrt((count * (count + 1.0) * (2.0 * count + 1.0) - tied / 2) / 24)
    z = (above - mean) / se
    if correction:
        z -= _wilcoxon._correction_sign(z, alternative, np) * 0.5 / se
    p = _stats_py._get_pvalue(z, _stats_py._SimpleNormal(), alternative, xp=np)
    if alternative == "two-sided":
        above, z = np.minimum(above, below), -np.abs(z)
    return _morestats.wilcoxon_result_object(above, p, None if method == "auto" else z)


def _kruskal_sums(*samples, axis=0):
    if not 2 <= len(samples) < 256:
        return None
    found = _rank_sums(samples, axis)
    if found is None or not all(x.shape[axis] for x in samples):
        return None
    sums, tied, _ = found
    counts = [np.asarray(x.shape[axis], np.float64) for x in samples]
    n = sum(counts)
    ties = 1 - tied / (n**3 - n)
    squares = sum(sums[:, i] ** 2 / count for i, count in enumerate(counts))
    h = 12.0 / (n * (n + 1)) * squares - 3 * (n + 1)
    h /= ties
    chi2 = _stats_py._SimpleChi2(np.asarray(len(samples) - 1, h.dtype))
    return _stats_py.KruskalResult(h, _stats_py._get_pvalue(h, chi2, alternative="greater", symmetric=False, xp=np))


def _from_sums(own, options):
    """A rank test over rows that needs no ranks of single numbers. NaN, exact
    p-values and all that is not usual go to scipy."""
    known = inspect.signature(own)

    def agrees(original) -> bool:
        r = np.random.default_rng(0)
        for x, some in ((r.normal(size=(9, 130)), ({},)), (r.integers(-20, 21, (9, 130)) * 0.5, options or ({},))):
            given = (x[:, :60], x[:, 60:]) if own is not _wilcoxon_sums else (x,)
            for option in some:
                a, b = original(*given, axis=1, **option), own(*given, axis=1, **option)
                if any(p.tobytes() != q.tobytes() for p, q in zip(a, b, strict=True)):
                    return False
                if hasattr(a, "zstatistic") != hasattr(b, "zstatistic") or hasattr(a, "zstatistic") and a.zstatistic.tobytes() != b.zstatistic.tobytes():
                    return False
        return True

    def make(original):
        def wrapper(*args, **kwargs):
            if args and type(args[0]) is np.ndarray and args[0].ndim == 2 and args[0].size >= MIN_RANKS // 2 and not split.in_worker():
                try:
                    given = known.bind(*args, **kwargs)
                except TypeError:
                    given = None
                if given is not None and trusted(own.__name__, lambda: agrees(original), args[0].size, WORTH):
                    found = own(*given.args, **given.kwargs)
                    if found is not None:
                        return found
            return original(*args, **kwargs)

        return wrapper

    return make


TESTS = {
    "mannwhitneyu": _from_sums(_mannwhitneyu_sums, ({"alternative": "less", "method": "asymptotic"}, {"alternative": "greater", "use_continuity": False})),
    "wilcoxon": _from_sums(_wilcoxon_sums, ({"alternative": "less", "method": "asymptotic"}, {"alternative": "greater", "correction": True})),
    "kruskal": _from_sums(_kruskal_sums, ()),
}


def _density(points, values, xi, cholesky):
    """The estimate with our own loop. The triangular solves are scipy's.

    BLAS does it on threads that then stay busy, waiting for more work, for
    longer than all of this takes. Small parts it solves on the spot. From
    three dimensions on it gives other last bits for other counts."""

    def solved(x):
        if x.shape[1] > 2 or not np.isfinite(x).all():
            return np.ascontiguousarray(solve_triangular(cholesky, x.T, lower=True).T)
        return np.concatenate([dtrsm(1.0, cholesky, x[i : i + SOLVES].T, lower=1).T for i in range(0, len(x), SOLVES)])

    points, places = solved(points), solved(xi)
    norm = (2 * np.pi) ** (-points.shape[1] / 2.0)
    for scale in np.diagonal(cholesky).tolist():
        norm /= scale
    made = np.empty(len(xi))
    _core.density(points, np.ascontiguousarray(values), places, norm, made)
    return made[:, None]


def _agree(function) -> bool:
    r = np.random.default_rng(0)
    points, values, xi, cholesky = r.normal(size=(64, 2)), r.random((64, 1)), r.normal(size=(99, 2)) * 4, np.array([[0.7, 0.0], [0.2, 0.4]])
    return function(points, values, xi, cholesky, np.dtype(float)).tobytes() == _density(points, values, xi, cholesky).tobytes()


class _Estimate:
    """gaussian_kernel_estimate[type](points, values, xi, cholesky, dtype):
    every row of xi for itself. They go through a triangular solve first,
    where BLAS gives other last bits for other row counts from 3 dimensions."""

    def __init__(self, original, own):
        self._original, self._own = original, own

    def __getitem__(self, spec):
        function = self._original[spec]

        def estimate(points, values, xi, *after):
            alike = [points, values, xi, after[0]] if len(after) == 2 else [None]
            if self._own and all(plain(x) and x.ndim == 2 and x.dtype == np.float64 for x in alike) and after[1] == np.float64:
                if values.shape[1] == 1 and xi.shape[1] == points.shape[1] and len(points) * len(xi) >= MIN_PAIRS:
                    if trusted("density", lambda: _agree(function)):
                        return _density(points, values, xi, after[0])
            if plain(xi) and xi.ndim == 2 and xi.shape[1] <= 2 and len(points) * len(xi) >= MIN_PAIRS:
                found = split.pieces(lambda lo, hi: function(points, values, xi[lo:hi], *after), split.bounds(len(xi), len(xi) // 16))
                if found is not None:
                    return np.concatenate(found)
            return function(points, values, xi, *after)

        return estimate


def _own_moment(a, order, axis, center):
    """The moment, or None where scipy is to work it out, or to warn."""
    out = np.empty(a.shape[:axis] + a.shape[axis + 1 :])
    return out if _core.central_moment(a, axis, center, float(order), out) == 0 else None


def _moment(original):
    """skew and kurtosis are made of these."""

    def agrees():
        x = np.random.default_rng(0).normal(size=(5, 7, 300)) + 0.1
        for axis in range(3):
            y = np.moveaxis(x, 2, axis).copy()
            center = np.mean(y, axis=axis, keepdims=True)
            for order in (2, 3, 4):
                own = _own_moment(y, order, axis, center)
                if own is None or own.tobytes() != original(y, order, axis, center=center).tobytes():
                    return False
        return True

    def wrapper(a, order, axis, *, center=None, xp=None):
        if center is not None and type(a) is np.ndarray and type(center) is np.ndarray and a.dtype == np.float64 == center.dtype and a.size >= MIN_MOMENTS:
            if type(order) is int and 2 <= order <= 8 and type(axis) is int and -a.ndim <= axis < a.ndim and a.flags.c_contiguous:
                axis = axis % a.ndim
                if center.shape == (*a.shape[:axis], 1, *a.shape[axis + 1 :]) and trusted("moments", agrees, a.size, WORTH):
                    found = _own_moment(a, order, axis, center)
                    if found is not None:
                        return found
        return original(a, order, axis, center=center, xp=xp)

    return wrapper


_HALF = (1 << 64) - 1


def _drawn(sample, count, bits):
    """count rows of numbers from the sample, as bits (a PCG64) says, or None."""
    made = np.empty((count, len(sample)), sample.dtype)
    with bits.lock:
        now = bits.state
        state, step = now["state"]["state"], now["state"]["inc"]
        after = _core.resample(sample, state >> 64, state & _HALF, step >> 64, step & _HALF, bool(now["has_uint32"]), now["uinteger"], made)
        if after is None:
            return None
        high, low, has, half = after
        bits.state = {**now, "state": {"state": high << 64 | low, "inc": step}, "has_uint32": int(has), "uinteger": half}
    return made


def _bootstrap_resample(original):
    def agrees():
        ours, theirs = np.random.PCG64(1), np.random.PCG64(1)
        rng = np.random.Generator(theirs)
        for n, count in ((7, 11), (50_001, 3), (2, 1), (3, 1)):
            x = np.arange(n) * 1.0
            if _drawn(x, count, ours).tobytes() != x[rng.integers(0, n, (count, n))].tobytes() or repr(ours.state) != repr(theirs.state):
                return False
        return True

    def wrapper(sample, n_resamples=None, rng=None, *, xp):
        if type(sample) is np.ndarray and sample.ndim == 1 and sample.dtype.char in "dfl" and sample.flags.c_contiguous and type(n_resamples) is int and n_resamples > 0:
            if type(rng) is np.random.Generator and type(rng.bit_generator) is np.random.PCG64 and 1 < len(sample) and n_resamples * len(sample) >= MIN_DRAWS:
                if trusted("resample", agrees):
                    made = _drawn(sample, n_resamples, rng.bit_generator)
                    if made is not None:
                        return made
        return original(sample, n_resamples, rng, xp=xp)

    return wrapper


class _Functions(Module):
    """scipy.special for the tests after Kolmogorov and Smirnov."""

    def _agrees(self):
        return all(_core.smirnov(n, x) == self._original.smirnov(n, x) for n, x in ((300.0, 0.05), (1000.0, 0.02), (1000.0, 0.0605), (2500.0, 0.0123)))

    def smirnov(self, n, x, *args, **kwargs):
        if not args and not kwargs and isinstance(n, _NUMBERS) and isinstance(x, _NUMBERS) and n >= MIN_TERMS and trusted("smirnov", self._agrees, n, WORTH_TERMS):
            found = _core.smirnov(float(n), float(x))
            if found == found:
                return np.float64(found)
        return self._original.smirnov(n, x, *args, **kwargs)


def install():
    alike = Module(_ksstats.scipy)
    alike.special = _Functions(_ksstats.scipy.special)
    put(_ksstats, "scipy", alike)
    patch(_resampling, "_bootstrap_resample", _bootstrap_resample)
    patch(_stats_py, "_moment", _moment)
    patch(scipy.stats, "rankdata", _rankdata)
    for name, make in TESTS.items():
        patch(scipy.stats, name, make)
    patch(_stats_py, "_rankdata", _ranks)
    for module in (_correlation, _mannwhitneyu, _wilcoxon):
        put(module, "_rankdata", _stats_py._rankdata)
    for name in ("gaussian_kernel_estimate", "gaussian_kernel_estimate_log"):
        put(_kde, name, _Estimate(getattr(_kde, name), name == "gaussian_kernel_estimate"))

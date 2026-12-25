"""Distributions at many places, the studentized range and correlations."""
from __future__ import annotations

import numpy as np
import scipy.stats
import scipy.stats._stats as _stats
import scipy.stats._stats_py as _stats_py

from . import _core
from ._common import patch, spread, trusted

# Places worth threads, for functions that take long and for quick ones, and
# those of a part.
MIN_PLACES = 3 << 16
MIN_QUICK_PLACES = 1 << 20
STEP = 1 << 11
# More of them only wait for each other between the steps of a function.
MOST_THREADS = 6
# From here on scipy has another formula for the studentized range.
MOST_FREEDOM = 100000
# What is a number here.
_NUMBERS = (int, float, np.integer, np.floating)

# Distributions whose functions take each place for itself, and gain by it.
# Those made of gammainc and the like have their threads in there already.
_LONG = {type(scipy.stats.t)}
_QUICK = {type(getattr(scipy.stats, name)) for name in ("expon", "gumbel_l", "halfnorm", "norm", "triang")}


def _over_places(original):
    quick = original.__name__ not in ("logcdf", "logsf")

    def wrapper(self, x, *args, **kwds):
        worth = type(x) is np.ndarray and (type(self) in _LONG and x.size >= MIN_PLACES or quick and type(self) in _QUICK and x.size >= MIN_QUICK_PLACES)
        if worth and x.dtype == np.float64 and x.dtype.isnative and x.flags.c_contiguous:
            if all(isinstance(v, _NUMBERS) for v in (*args, *kwds.values())) and np.geterr()["under"] == "ignore":
                places, made = x.reshape(-1), np.empty(x.size)

                def job(lo, hi):
                    # What has a warning is done again as a whole.
                    with np.errstate(divide="raise", over="raise", invalid="raise"):
                        part = original(self, places[lo:hi], *args, **kwds)
                    if part.dtype != made.dtype:
                        raise TypeError("another type")
                    made[lo:hi] = part

                if spread(job, x.size, STEP, MOST_THREADS, parts=1) is not None:
                    return made.reshape(x.shape)
        return original(self, x, *args, **kwds)

    return wrapper


def _range(q, k, df, density):
    """The density or distribution of the studentized range, or None."""
    q, k, df = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (q, k, df)))
    if not q.size or not all(np.isfinite(v).all() for v in (q, k, df)) or not (df < MOST_FREEDOM).all():
        return None
    each, back = np.unique(np.stack([v.reshape(-1) for v in (q, k, df)]), axis=1, return_inverse=True)
    constant = _stats._studentized_range_pdf_logconst if density else _stats._studentized_range_cdf_logconst
    made = np.empty(each.shape[1])
    if not _core.studentized(*each, np.array([constant(*v) for v in each[1:].T.tolist()]), density, made):
        return None
    return made[back.reshape(-1)].reshape(q.shape)


def _studentized(density):
    def make(original):
        def agrees():
            q, k, df = np.array([0.7, 3.6]), np.array([3.0, 5.0]), np.array([7.0, 40.0])
            found = _range(q, k, df, density)
            return found is not None and np.asarray(original(scipy.stats.studentized_range, q, k, df)).tobytes() == found.tobytes()

        def wrapper(self, x, k, df):
            if trusted(f"studentized {density}", agrees, np.size(x), 4):
                found = _range(x, k, df, density)
                if found is not None:
                    return found[()] if density else np.clip(found[()], 0, 1)
            return original(self, x, k, df)

        return wrapper

    return make


def _line(x):
    """A line less its mean, as a line of length 1; None in special cases."""
    if (x == x[0]).all():
        return None
    mean = np.add.reduce(x) / x.size
    x = x - mean
    most = np.maximum.reduce(np.abs(x))
    if not 0 < most < np.inf:
        return None
    part = x / most
    size = most * np.sqrt(np.add.reduce(part * part))
    if not size >= np.finfo(np.float64).eps ** 0.75 * abs(mean):
        return None
    return x / size


def _pearson(x, y, alternative):
    a, b = _line(x), _line(y)
    if a is None or b is None:
        return None
    r = np.vecdot(a, b)
    if not np.isfinite(r):
        return None
    r = np.float64(min(max(r, -1.0), 1.0))
    n = np.asarray(float(x.size))
    half = np.asarray(n / 2 - 1)
    known = _stats_py._SimpleBeta(half, half, loc=-1, scale=2)
    p = _stats_py._get_pvalue(np.asarray(r), known, alternative, xp=np)
    return _stats_py.PearsonRResult(statistic=r, pvalue=np.asarray(p)[()], n=n, alternative=alternative, x=x, y=y, axis=-1)


def _pearsonr(original):
    def agrees():
        rng = np.random.default_rng(0)
        for n in (3, 40, 1001):
            x = rng.normal(size=(2, n))
            for alternative in ("two-sided", "less"):
                a, b = original(*x, alternative=alternative), _pearson(*x, alternative)
                if (a.statistic, a.pvalue) != (b.statistic, b.pvalue) or type(a.pvalue) is not type(b.pvalue):
                    return False
        return True

    def wrapper(x, y, *, alternative="two-sided", method=None, axis=0):
        lines = type(x) is np.ndarray is type(y) and x.ndim == 1 == y.ndim and x.dtype == np.float64 == y.dtype and 3 <= x.size == y.size
        if lines and method is None and type(axis) is int and axis in (0, -1) and alternative in ("two-sided", "less", "greater") and trusted("pearson", agrees):
            with np.errstate(all="ignore"):
                found = _pearson(x, y, alternative)
            if found is not None:
                return found
        return original(x, y, alternative=alternative, method=method, axis=axis)

    return wrapper


def _direct(original):
    """Lines of numbers without a NaN: scipy looks at the names of all
    arguments first, which takes longer than the test itself."""

    def wrapper(*samples, **kwargs):
        if not kwargs and len(samples) >= 2 and all(type(x) is np.ndarray and x.ndim == 1 and x.dtype == np.float64 and x.size >= 3 for x in samples):
            if original.__name__ != "linregress" or len(samples) == 2 and samples[0].size == samples[1].size:
                if all(np.isfinite(np.add.reduce(x)) for x in samples):
                    return original(*samples, _no_deco=True)
        return original(*samples, **kwargs)

    return wrapper


def install():
    for name in ("kruskal", "linregress", "f_oneway"):
        patch(scipy.stats, name, _direct)
    for name in ("pdf", "logpdf", "cdf", "logcdf", "sf", "logsf"):
        patch(scipy.stats.rv_continuous, name, _over_places)
    kind = type(scipy.stats.studentized_range)
    patch(kind, "_cdf", _studentized(False))
    patch(kind, "_pdf", _studentized(True))
    patch(scipy.stats, "pearsonr", _pearsonr)

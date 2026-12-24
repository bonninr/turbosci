"""Filters over channels, and Fourier transforms."""
from __future__ import annotations

import functools
import os

import numpy as np
import scipy.fft
import scipy.fft._duccfft as _duccfft
import scipy.fft._duccfft.basic as _fft
import scipy.fft._duccfft.helper as _fft_helper
import scipy.signal
import scipy.signal._signaltools as _signaltools
import scipy.signal._upfirdn as _upfirdn
from turbonum import split, threads

from . import _core, spectra
from ._common import MIN_ITEMS, Module, filled, in_order, other_axis, patch, plain, put, rows, spread_onto, trusted
from .spectra import LANES

# The most terms of a recursion in our own loop.
MOST_TERMS = 16
MIN_FFT = 1 << 18
MIN_LINES = 1 << 10


def _filter(name, given, x, axis):
    """The four filters with our own loops on all cores, or None."""
    if type(x) is not np.ndarray or x.dtype != np.float64 or x.size < MIN_LINES or not x.flags.c_contiguous or not x.flags.aligned:
        return None
    if type(axis) is not int or not -x.ndim <= axis < x.ndim:
        return None
    axis, twice, apart = axis % x.ndim, name.endswith("filtfilt"), name.startswith("sos")
    start, edge = None, 0
    if apart:
        b, a = given[0], None
        if type(b) is not np.ndarray or b.dtype != np.float64 or b.ndim != 2 or b.shape[1] != 6 or not len(b) or not (b[:, 3] == 1).all():
            return None
        if twice:
            taps = 2 * len(b) + 1 - min((b[:, 2] == 0).sum(), (b[:, 5] == 0).sum())
            start = _signaltools.sosfilt_zi(b)
    else:
        b, a = (np.atleast_1d(c) for c in given)
        taps = max(b.size, a.size)
        if not all(plain(c) and c.ndim == 1 and c.size and c.dtype.itemsize <= 8 for c in (b, a)) or a.size < 2 or taps > MOST_TERMS or not a[0]:
            return None
        if twice:
            start = _signaltools.lfilter_zi(b, a)
        b, a = (np.concatenate([c, np.zeros(taps - c.size)]) for c in (b, a))
        if a[0] != 1:
            with np.errstate(all="ignore"):
                b, a = b / a[0], a / a[0]
    if twice:
        edge = 3 * int(taps)
        if x.shape[axis] <= edge:
            return None
    made = np.empty((*x.shape[:axis], *x.shape[axis + 1 :], x.shape[axis]) if apart else x.shape)
    if not _core.line_filter(np.ascontiguousarray(b), a, start, edge, x, axis, apart, made):
        return None
    return np.moveaxis(made, -1, axis) if apart else made


def _filter_agrees(function) -> bool:
    r, name = np.random.default_rng(0), function.__name__
    x = r.normal(size=(41, 99))
    if name.startswith("sos"):
        given = [(scipy.signal.butter(n, 0.2, output="sos"),) for n in (2, 5, 6)]
    else:
        given = [([1.0, 0.3], [2.0, -0.5, 0.2, 0.1]), ([0.2, 0.1, 0.4], [1.0, -0.4])]
    return all(function(*c, x, axis=axis).tobytes() == _filter(name, c, x, axis).tobytes() for c in given for axis in (0, 1))


def _channels(original):
    """lfilter(b, a, x), sosfilt(sos, x) and the like without a state."""
    before = {"lfilter": 2, "filtfilt": 2, "sosfilt": 1, "sosfiltfilt": 1}[original.__name__]
    # Rows that pay for the preparations of a call.
    least = 64 if original.__name__.endswith("filtfilt") else 1

    def wrapper(*args, **kwargs):
        if len(args) in (before + 1, before + 2) and set(kwargs) <= ({"axis"} if len(args) == before + 1 else set()):
            x, axis = args[before], args[before + 1] if len(args) == before + 2 else kwargs.get("axis", -1)
            if trusted(original.__name__, lambda: _filter_agrees(original)):
                found = _filter(original.__name__, args[:before], x, axis)
                if found is not None:
                    return found
            other = other_axis(x, axis)
            if other is not None:
                axis %= x.ndim
                found = rows(lambda part: original(*args[:before], part, axis=axis), x, other, least)
                if found is not None:
                    return found
        return original(*args, **kwargs)

    return wrapper


def _remembered(original):
    """The state a filter starts from, for the last few filters. It comes from
    BLAS, whose threads stay busy for a while after each call, and every part
    of the input asks for it again."""
    known: dict = {}

    def wrapper(*args, **kwargs):
        if kwargs or not all(plain(x) for x in args):
            return original(*args, **kwargs)
        key = tuple((x.dtype.str, x.shape, x.tobytes()) for x in args)
        found = known.get(key)
        if found is None:
            found = original(*args)
            if len(known) >= 16:
                known.clear()
            known[key] = found.copy()
            return found
        return found.copy()

    return wrapper


def _upfirdn_apply(original):
    def agrees():
        r = np.random.default_rng(0)
        for axis, up, down in ((0, 3, 2), (1, 3, 2), (1, 1, 4), (1, 5, 1)):
            x, h = r.normal(size=(37, 45)), r.normal(size=7 * up)
            shape = [37, 45]
            shape[axis] = _upfirdn._output_len(7 * up, shape[axis], up, down)
            made = [np.zeros(shape), np.zeros(shape)]
            original(x, h, made[0], up, down, axis, 0, 0.0)
            if not _core.line_resample(x, h, made[1], up, down, axis) or made[0].tobytes() != made[1].tobytes():
                return False
        return True

    def wrapper(x, h, out, up, down, axis, mode, cval):
        if x.dtype == np.float64 == out.dtype and out.size >= MIN_LINES and mode == 0 and cval == 0 and trusted("upfirdn", agrees):
            if _core.line_resample(x, h, out, up, down, axis):
                return None
        if x.ndim > 1 and out.size >= MIN_ITEMS:
            other = max((i for i in range(x.ndim) if i != axis), key=lambda i: x.shape[i])
            head = (slice(None),) * other

            def job(lo, hi):
                part = (*head, slice(lo, hi))
                original(x[part], h, out[part], up, down, axis, mode, cval)

            if split.pieces(job, split.bounds(x.shape[other])) is not None:
                return None
        return original(x, h, out, up, down, axis, mode, cval)

    return wrapper


def _sosfilt(original):
    """Sections over lines, in place, with the state each line starts from."""

    def fits(*arrays):
        return all(plain(x) and x.dtype == np.float64 and x.flags.carray for x in arrays[1:]) and plain(arrays[0]) and arrays[0].dtype == np.float64

    def agrees():
        r = np.random.default_rng(0)
        sos, x, state = r.normal(size=(2, 6)) / 4, r.normal(size=(9, 99)), r.normal(size=(9, 2, 2))
        sos[:, 3] = 1
        y, after = x.copy(), state.copy()
        original(sos, x, state)
        return _core.line_filter_on(sos, y, after) and x.tobytes() == y.tobytes() and state.tobytes() == after.tobytes()

    def wrapper(sos, x, zi):
        if fits(sos, x, zi) and x.size >= MIN_LINES and trusted("sections", agrees):
            if _core.line_filter_on(np.ascontiguousarray(sos), x, zi):
                return None
        return original(sos, x, zi)

    return wrapper


def _median(image, size):
    """Medians with zeros past the edges, or None. scipy picks another of the
    zeros or NaN than ndimage does, so images with either are left to it."""
    if type(image) is not np.ndarray or image.ndim != 2 or image.dtype.char not in "df" or image.size < MIN_LINES or not image.flags.c_contiguous:
        return None
    if size.shape != (2,) or size.min() < 1 or not (size % 2).all() or size.prod() > 64:
        return None
    made = np.empty_like(image)
    done = _core.image_rank(image, int(size.prod()) // 2, np.ones(size, bool), made, 4, 0.0, [0, 0], False)
    return made if done else None


def _median_agrees(function) -> bool:
    x = np.random.default_rng(0).normal(size=(33, 143))
    return all(function(y, size).tobytes() == _median(y, size).tobytes() for y in (x, x.astype("f4")) for size in (np.array([3, 3]), np.array([5, 3])))


class _Sigtools(Module):
    def _medfilt2d(self, image, size):
        """Rows with those around them; past the edges there are zeros."""
        function = self._original._medfilt2d
        found = _median(image, size)
        if found is not None and trusted("medfilt2d", lambda: _median_agrees(function)):
            return found
        if plain(image) and image.ndim == 2 and image.size >= MIN_ITEMS and size.shape == (2,) and size.min() > 0:
            n, reach = len(image), int(size[0]) // 2
            made = np.empty(image.shape, dtype=image.dtype)

            def job(lo, hi):
                first = max(lo - reach, 0)
                made[lo:hi] = function(image[first : hi + reach], size)[lo - first : hi - first]

            if split.pieces(job, split.bounds(n, n // (4 * reach + 4))) is not None:
                return made
        return function(image, size)


class _Fft(Module):
    """scipy's C code for Fourier transforms of matrices.

    The lines are worked on in groups that fill a vector register, and lines
    left over get other last bits at times. Parts of LANES lines keep the
    groups. Arrays with more axes are grouped in another way."""

    def _lines(self, function, input, axis, output, *after):
        n, most = input.shape[1 - axis], self.most_workers()
        if self.shares_lines():
            # Every worker gets the same number of whole groups. The groups
            # left over go to fewer of them, and the last few lines to one.
            lo = 0
            while lo < n:
                groups = (n - lo) // LANES
                workers = max(min(most, groups), 1)
                hi = lo + groups // workers * workers * LANES if groups else n
                part = (slice(None),) * (1 - axis) + (slice(lo, hi),)
                try:
                    function(input[part], (axis,), *after, output[part], workers)
                except RuntimeError:  # no threads to be had, before any line was touched
                    function(input[part], (axis,), *after, output[part], 1)
                lo = hi
            return

        def job(lo, hi):
            part = (slice(None),) * (1 - axis) + (slice(lo, hi),)
            function(input[part], (axis,), *after, output[part], 1)

        if spread_onto(job, input, output, input.shape[1 - axis], LANES) is None:
            function(input, (axis,), *after, output, 1)

    def lines(self, name, input, axis, output, *after):
        self._lines(getattr(self._original, name), input, axis, output, *after)

    def most_workers(self) -> int:
        return min(threads(), _workers())

    def shares_lines(self) -> bool:
        return self.most_workers() > 1 and trusted(f"workers {_workers()}", self._workers_agree)

    def _workers_agree(self):
        """Lines shared among the workers of scipy's C code against one."""
        x = np.random.default_rng(0).normal(size=(LANES * _workers(), 420))
        for axis, y in ((1, x), (0, x.T)):
            made = [np.empty(y.shape, complex) for _ in range(2)]
            for out, workers in zip(made, (1, _workers())):
                self._original.c2c(y, (axis,), True, 0, out, workers)
            if made[0].tobytes() != made[1].tobytes():
                return False
        return True

    def _axes(self, input, axes, norm, workers):
        """The axes from 0 up, or nothing where the call is to stay whole. With
        workers of its own, scipy groups the lines in another way. A
        factor belongs to one of two axes, so both together have none."""
        if workers != 1 or input.ndim != 2 or input.size < MIN_FFT or input.dtype.char not in "fdFD" or split.in_worker() or threads() < 2:
            return []
        axes = [axis + 2 if axis < 0 else axis for axis in axes]
        return axes if axes in ([0], [1]) or sorted(axes) == [0, 1] and norm == 0 else []

    def c2c(self, input, axes, forward, norm, out, workers):
        found = self._axes(input, axes, norm, workers)
        if len(found) == 2:  # the axis with the shorter step in memory goes first
            found.sort(key=lambda axis: input.strides[axis])
            if input.dtype.kind != "c" or not input.flags.forc or out is not None:
                found = []
        if found:
            made = np.empty(input.shape, np.result_type(input.dtype, "F")) if out is None else out
            for axis in found:
                self._lines(self._original.c2c, input, axis, made, forward, norm)
                input = made
            return made
        return self._original.c2c(input, axes, forward, norm, out, workers)

    def r2c(self, input, axes, forward, norm, out, workers):
        # The last axis first, from real to complex.
        found = self._axes(input, axes, norm, workers)
        if found and out is None:
            shape = list(input.shape)
            shape[found[-1]] = shape[found[-1]] // 2 + 1
            made = np.empty(shape, np.result_type(input.dtype, "F"))
            self._lines(self._original.r2c, input, found[-1], made, forward, norm)
            for axis in found[:-1]:
                self._lines(self._original.c2c, made, axis, made, forward, norm)
            return made
        return self._original.r2c(input, axes, forward, norm, out, workers)

    def c2r(self, input, axes, length, forward, norm, out, workers):
        found = self._axes(input, axes, norm, workers)
        if len(found) == 1 and out is None:
            shape = list(input.shape)
            shape[found[0]] = length
            made = np.empty(shape, input.real.dtype)
            self._lines(self._original.c2r, input, found[0], made, length, forward, norm)
            return made
        found = self._axes(input, axes, 0, workers)
        if len(found) == 2 and out is None and norm in (0, 1, 2) and input.dtype.kind == "c":
            # From complex to real along the last of them. The factor comes at
            # the very end in either case.
            half = np.empty_like(input)
            self._lines(self._original.c2c, input, found[0], half, forward, 0)
            shape = list(input.shape)
            shape[found[1]] = length
            made = np.empty(shape, input.real.dtype)
            self._lines(self._original.c2r, half, found[1], made, length, forward, 0)
            if norm:
                count = np.longdouble(made.size)
                made *= made.dtype.type(1 / (count if norm == 2 else np.sqrt(count)))
            return made
        return self._original.c2r(input, axes, length, forward, norm, out, workers)


@functools.cache
def _workers() -> int:
    """How many threads scipy's C code for Fourier transforms has at most."""
    try:
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        wish = os.environ.get("DUCC0_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "0"))
        return min(cores, int(wish) or cores)
    except ValueError:
        return 1


def _large(x, least=MIN_FFT) -> bool:
    return type(x) is np.ndarray and x.dtype.char in "fdFD" and x.dtype.isnative and x.ndim > 0 and x.size >= least


def _fix_shape(original):
    """Input cut or lengthened with zeros."""

    def wrapper(x, shape, axes):
        if _large(x):
            wanted = list(x.shape)
            for n, axis in zip(shape, axes):
                wanted[axis] = n
            if any(n > given for n, given in zip(wanted, x.shape)) and min(wanted) > 0:
                made = filled(wanted, x)
                if made is not None:
                    return made, True
        return original(x, shape, axes)

    return wrapper


def _from_complex(original):
    """Transforms that make real numbers complex before anything else."""

    def wrapper(x, *args, **kwargs):
        if _large(x) and x.dtype.kind == "f":
            made = filled(x.shape, x, np.result_type(x.dtype, "F"))
            if made is not None:
                x = made
        return original(x, *args, **kwargs)

    return wrapper


def _copy(original):
    def wrapper(x, **kwargs):
        if spectra.is_new(x):
            return x
        if _large(x) and in_order(x):
            made = filled(x.shape, x)
            if made is not None:
                return made
        return original(x, **kwargs)

    return wrapper


def _hilbert(original):
    def own(x, N, axis):
        N = x.shape[axis] if N is None else N
        found = scipy.fft.fft(x, N, axis=axis)
        # Past zero twice the positive frequencies, and no negative ones.
        if not found.flags.c_contiguous or not _core.one_sided(found, axis % x.ndim, (N + 1) // 2, N // 2 + 1):
            return None
        return scipy.fft.ifft(found, axis=axis)

    def agrees():
        x = np.random.default_rng(0).normal(size=(17, 40)) - 1
        return all(original(x, N, axis).tobytes() == own(x, N, axis).tobytes() for N in (None, 21, 50) for axis in (0, 1, -1))

    def wrapper(x, N=None, axis=-1):
        if _large(x) and x.dtype.kind == "f" and x.ndim > 1 and (N is None or type(N) is int and N > 0):
            if type(axis) is int and -x.ndim <= axis < x.ndim and trusted("hilbert", agrees):
                if axis in (-1, 1) and spectra.fits(x):
                    return spectra.analytic(x, x.shape[1] if N is None else N)
                found = own(x, N, axis)
                if found is not None:
                    return found
        return original(x, N, axis)

    return wrapper


def install():
    for module in (scipy.signal, _signaltools):
        patch(module, "hilbert", _hilbert)
    patch(_signaltools, "xp_copy", _copy)
    patch(_fft, "_fix_shape", _fix_shape)
    patch(_fft_helper, "_fix_shape", _fix_shape)
    for name in ("irfft", "hfft", "irfftn", "hfftn"):
        patch(_duccfft, name, _from_complex)
    patch(_duccfft, "irfft", spectra.irfft)
    patch(_signaltools, "_freq_domain_conv", spectra.freq_domain_conv)
    for name in ("lfilter", "filtfilt", "sosfilt", "sosfiltfilt"):
        patch(scipy.signal, name, _channels)
        patch(_signaltools, name, _channels)  # as decimate and others call it
    patch(_signaltools, "_sosfilt", _sosfilt)
    for name in ("lfilter_zi", "sosfilt_zi"):
        patch(_signaltools, name, _remembered)
    patch(_upfirdn, "_apply", _upfirdn_apply)
    put(_signaltools, "_sigtools", _Sigtools(_signaltools._sigtools))
    put(_fft, "pfft", _Fft(_fft.pfft))

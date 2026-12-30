"""Filters over channels, and Fourier transforms."""
from __future__ import annotations

import functools
import math
import os

import numpy as np
import scipy.fft
import scipy.fft._duccfft as _duccfft
import scipy.fft._duccfft.basic as _fft
import scipy.fft._duccfft.helper as _fft_helper
import scipy.signal
import scipy.signal._peak_finding as _peak_finding
import scipy.signal._signaltools as _signaltools
import scipy.signal._upfirdn as _upfirdn
from turbonum import split, threads
from turbonum.kernels import steady_products

from . import _core, spectra
from ._common import MIN_ITEMS, X86, Module, filled, in_order, other_axis, patch, plain, put, rows, spread, spread_onto, trusted
from .spectra import LANES

# The most terms of a recursion in our own loop.
MOST_TERMS = 16
MIN_FFT = 1 << 18
MIN_OWN_FFT = 1 << 14
# Numbers worth the comparison before the first use of the transforms.
WORTH = 1 << 16
MIN_LINE = 1 << 10
MIN_COSINES = 1 << 15
# Filters without feedback on threads.
MIN_STRAIGHT = 1 << 14
MOST_WEIGHTS = 1 << 10
MIN_WAVES = 1 << 17
MIN_LINES = 1 << 10


def _doubles(*arrays) -> bool:
    """Whether scipy works with float64 for these."""
    return all(plain(x) and x.dtype.itemsize <= 8 for x in arrays) and np.result_type(*arrays) == np.float64


def _filter(name, given, x, axis):
    """The four filters with our own loops on all cores, or None."""
    if type(axis) is not int or not -x.ndim <= axis < x.ndim:
        return None
    axis, twice, apart = axis % x.ndim, name.endswith("filtfilt"), name.startswith("sos")
    if twice and x.dtype != np.float64:  # the ends of its lines are turned around in its own type
        return None
    start, edge = None, 0
    if apart:
        b, a = given[0], None
        if type(b) is not np.ndarray or b.ndim != 2 or b.shape[1] != 6 or not len(b) or not _doubles(b, x) or not (b[:, 3] == 1).all():
            return None
        if twice:
            taps = 2 * len(b) + 1 - min((b[:, 2] == 0).sum(), (b[:, 5] == 0).sum())
            start = _signaltools.sosfilt_zi(b)
    else:
        b, a = (np.atleast_1d(c) for c in given)
        taps = max(b.size, a.size)
        if not all(c.ndim == 1 and c.size for c in (b, a)) or a.size < 2 or taps > MOST_TERMS or not _doubles(b, a, x) or not a[0]:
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
    if not _core.line_filter(np.ascontiguousarray(b, np.float64), a, start, edge, np.ascontiguousarray(x, np.float64), axis, apart, made):
        return None
    return np.moveaxis(made, -1, axis) if apart else made


def _sections_agree(function) -> bool:
    """Lines side by side, and one line for each number of sections."""
    r = np.random.default_rng(0)
    for lines, count in ((9, 3), *((1, count) for count in range(1, 9))):
        sos, x, state = r.normal(size=(count, 6)) / 4, r.normal(size=(lines, 70)), r.normal(size=(lines, count, 2))
        sos[:, 3] = 1
        y, after = x.copy(), state.copy()
        function(sos, x, state)
        if not _core.line_filter_on(sos, y, after) or x.tobytes() != y.tobytes() or state.tobytes() != after.tobytes():
            return False
    return True


def _recursion_agrees() -> bool:
    function = _signaltools._sigtools._linear_filter
    r = np.random.default_rng(0)
    for lines, terms in ((9, 3), (9, 6), *((1, terms) for terms in (2, 3, 4, 5, 9))):
        b, a, x = r.normal(size=terms), np.append(1, r.normal(size=terms - 1) / 4), r.normal(size=(lines, 70))
        made = np.empty_like(x)
        if not _core.line_filter(b, a, None, 0, x, 1, False, made) or function(b, a, x, 1).tobytes() != made.tobytes():
            return False
    return True


def _channels(original):
    """lfilter(b, a, x), sosfilt(sos, x) and the like without a state."""
    name = original.__name__
    before = {"lfilter": 2, "filtfilt": 2, "sosfilt": 1, "sosfiltfilt": 1}[name]
    # Rows that pay for the preparations of a call.
    least = 64 if name.endswith("filtfilt") else 1
    # Of these scipy's own C code is quick for a few numbers.
    few = MIN_LINES if name == "lfilter" else 1

    def wrapper(*args, **kwargs):
        x = args[before] if len(args) > before else None
        if not plain(x) or x.size < few or len(args) > before + 2 or kwargs and (len(args) > before + 1 or set(kwargs) != {"axis"}):
            return original(*args, **kwargs)
        axis = args[before + 1] if len(args) == before + 2 else kwargs.get("axis", -1)
        kind, same = ("sections", lambda: _sections_agree(_scipys_sosfilt)) if before == 1 else ("recursion", _recursion_agrees)
        if trusted(kind, same, x.size, 1 << 15):
            found = _filter(name, args[:before], x, axis)
            if found is not None:
                return found
        other = other_axis(x, axis) if x.flags.c_contiguous else None  # else scipy lays the result out in another way
        if other is not None:
            axis %= x.ndim
            found = rows(lambda part: original(*args[:before], part, axis=axis), x, other, least)
            if found is not None:
                return found
        return original(*args, **kwargs)

    return wrapper


_scipys_sosfilt = _signaltools._sosfilt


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
        for lines, axis, up, down in ((17, 0, 3, 2), (17, 1, 5, 1), (1, 1, 1, 4), (2, 0, 5, 1)):
            x, h = r.normal(size=(45, lines) if axis == 0 else (lines, 45)), r.normal(size=7 * up)
            shape = list(x.shape)
            shape[axis] = _upfirdn._output_len(7 * up, shape[axis], up, down)
            made = [np.zeros(shape), np.zeros(shape)]
            original(x, h, made[0], up, down, axis, 0, 0.0)
            if not _core.line_resample(x, h, made[1], up, down, axis) or made[0].tobytes() != made[1].tobytes():
                return False
        return True

    def wrapper(x, h, out, up, down, axis, mode, cval):
        if x.dtype == np.float64 == out.dtype and out.size >= MIN_LINES and mode == 0 and cval == 0 and trusted("upfirdn", agrees, x.size * h.size // up, 1 << 18):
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

    def wrapper(sos, x, zi):
        if fits(sos, x, zi) and trusted("sections", lambda: _sections_agree(original), x.size, 1 << 15):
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
    x = np.random.default_rng(0).normal(size=(17, 71))
    return all(function(y, size).tobytes() == _median(y, size).tobytes() for y in (x, x.astype("f4")) for size in (np.array([3, 3]), np.array([5, 3])))


class _Sigtools(Module):
    def _medfilt2d(self, image, size):
        """Rows with those around them; past the edges there are zeros."""
        function = self._original._medfilt2d
        found = _median(image, size)
        if found is not None and trusted("medfilt2d", lambda: _median_agrees(function), image.size, 1 << 14):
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

    def _lines(self, name, input, axis, output, *after):
        forward, norm = after[-2:]
        if input.dtype.char in "dD" and self._own(input, axis, output, forward, _factor(norm, output.shape[axis] if name == "c2r" else input.shape[axis]), 1e250 if output is input else 0.0, name == "c2c" and input.dtype.char == "d"):
            return
        function = getattr(self._original, name)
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
        self._lines(name, input, axis, output, *after)

    def _own(self, input, axis, output, forward, factor, limit=0.0, mirrored=False) -> bool:
        """One axis by our own loops, if they have its length."""
        if not trusted("fourier", self._own_agree, input.size, WORTH):
            return False
        return _core.fourier(input, axis, output, forward, factor, mirrored, limit) is True

    def _own_agree(self):
        r = np.random.default_rng(0)
        f = self._original
        for n in (120, 121, 154, 1000):
            z = r.normal(size=(2, n)) + 1j * r.normal(size=(2, n))
            for forward in (True, False):
                for name, x, after in (("c2c", z, ()), ("r2c", z.real.copy(), ()), ("c2r", z[:, : n // 2 + 1], (n,))):
                    made = getattr(f, name)(x, (1,), *after, forward, 0, None, 1)
                    own = np.empty_like(made)
                    found = _core.fourier(x, 1, own, forward, 1.0)
                    if found is None and name == "c2c" or found and made.tobytes() != own.tobytes():
                        return False
        return True

    def _axis_by_axis(self, name, input, axes, forward, norm, out, length=None):
        """All of a transform of double precision by our own loops, in scipy's
        order of the axes; None if it is not for them."""
        d = input.ndim
        axes = [axis + d if axis < 0 else axis for axis in axes]
        if input.dtype.char != ("d" if name == "r2c" else "D") and name + input.dtype.char != "c2cd" or not input.dtype.isnative:
            return None
        if input.size < MIN_OWN_FFT or out is not None and out is not input or len(set(axes)) < len(axes) or not all(0 <= axis < d for axis in axes):
            return None
        real = name != "c2c" or input.dtype.char == "d"
        *rest, last = axes
        shape = list(input.shape)
        if name == "c2r":
            shape[last] = length
        if real and name == "c2c" and rest and d > 2:
            return None  # to be mirrored about more axes
        if not all(_core.has_fourier(shape[axis], real and axis == last, d == 1, math.prod(shape) // shape[axis]) for axis in axes):
            return None
        if not trusted("fourier", self._own_agree, input.size, WORTH):
            return None
        factor = _factor(norm, math.prod(shape[axis] for axis in axes))
        if not real:
            made, limit = (np.empty(shape, complex), 0.0) if out is None else (out, 1e200)
            axes = _in_turn(axes, input, made)
            for axis in axes:
                if not self._own(input, axis, made, forward, factor, limit):
                    return None
                input, factor, limit = made, 1.0, 0.0
            return made
        if name == "c2r":
            if rest:
                half = np.empty(input.shape, complex)
                for axis in _in_turn(rest, input, half):
                    if not self._own(input, axis, half, forward, 1.0):
                        return None
                    input = half
            made = np.empty(shape)
            return made if self._own(input, last, made, forward, factor) else None
        whole = name == "c2c"
        if not whole:
            shape[last] = shape[last] // 2 + 1
        made = np.empty(shape, complex)
        if whole and rest:
            part = made[: shape[0] // 2 + 1] if last == 0 else made[:, : shape[1] // 2 + 1]
            return made if self._own(input, last, part, forward, factor) and self._own(part, rest[0], part, forward, 1.0) and _core.fourier_mirror(made, last) else None
        return made if self._own(input, last, made, forward, factor, 0.0, whole) and all(self._own(made, axis, made, forward, 1.0) for axis in rest) else None

    def most_workers(self) -> int:
        return min(threads(), _workers())

    def shares_lines(self) -> bool:
        return self.most_workers() > 1 and trusted(f"workers {_workers()}", self._workers_agree)

    def _workers_agree(self):
        """Lines shared among the workers of scipy's C code against one."""
        x = np.random.default_rng(0).normal(size=(LANES * _workers(), 60))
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
        if input.size < MIN_OWN_FFT:
            return self._original.c2c(input, axes, forward, norm, out, workers)
        made = self._axis_by_axis("c2c", input, axes, forward, norm, out)
        if made is not None:
            return made
        found = self._axes(input, axes, norm, workers)
        if len(found) == 2:  # the axis with the shorter step in memory goes first
            found.sort(key=lambda axis: input.strides[axis])
            if input.dtype.kind != "c" or not input.flags.forc or out is not None:
                found = []
        if found:
            made = np.empty(input.shape, np.result_type(input.dtype, "F")) if out is None else out
            for axis in found:
                self._lines("c2c", input, axis, made, forward, norm)
                input = made
            return made
        return self._original.c2c(input, axes, forward, norm, out, workers)

    def r2c(self, input, axes, forward, norm, out, workers):
        if input.size < MIN_OWN_FFT:
            return self._original.r2c(input, axes, forward, norm, out, workers)
        made = self._axis_by_axis("r2c", input, axes, forward, norm, out)
        if made is not None:
            return made
        # The last axis first, from real to complex.
        found = self._axes(input, axes, norm, workers)
        if found and out is None:
            shape = list(input.shape)
            shape[found[-1]] = shape[found[-1]] // 2 + 1
            made = np.empty(shape, np.result_type(input.dtype, "F"))
            self._lines("r2c", input, found[-1], made, forward, norm)
            for axis in found[:-1]:
                self._lines("c2c", made, axis, made, forward, norm)
            return made
        return self._original.r2c(input, axes, forward, norm, out, workers)

    def c2r(self, input, axes, length, forward, norm, out, workers):
        if input.size < MIN_OWN_FFT:
            return self._original.c2r(input, axes, length, forward, norm, out, workers)
        made = self._axis_by_axis("c2r", input, axes, forward, norm, out, length)
        if made is not None:
            return made
        found = self._axes(input, axes, norm, workers)
        if len(found) == 1 and out is None:
            shape = list(input.shape)
            shape[found[0]] = length
            made = np.empty(shape, input.real.dtype)
            self._lines("c2r", input, found[0], made, length, forward, norm)
            return made
        found = self._axes(input, axes, 0, workers)
        if len(found) == 2 and out is None and norm in (0, 1, 2) and input.dtype.kind == "c":
            # From complex to real along the last of them. The factor comes at
            # the very end in either case.
            half = np.empty_like(input)
            self._lines("c2c", input, found[0], half, forward, 0)
            shape = list(input.shape)
            shape[found[1]] = length
            made = np.empty(shape, input.real.dtype)
            self._lines("c2r", half, found[1], made, length, forward, 0)
            if norm:
                count = np.longdouble(made.size)
                made *= made.dtype.type(1 / (count if norm == 2 else np.sqrt(count)))
            return made
        return self._original.c2r(input, axes, length, forward, norm, out, workers)


def _factor(norm, count) -> float:
    if norm not in (1, 2):
        return 1.0
    return float(1 / (np.longdouble(count) if norm == 2 else np.sqrt(np.longdouble(count))))


def _in_turn(axes, input, output):
    """The order in which scipy takes the axes of complex numbers: one with
    the numbers next to each other first."""
    axes, step = list(axes), input.itemsize
    if len(axes) > 1 and output is not input:
        if input.strides[axes[0]] != step and output.strides[axes[0]] == step:
            axes[0], axes[-1] = axes[-1], axes[0]
        else:
            for k in range(1, len(axes)):
                if input.strides[axes[k]] == step:
                    axes[0], axes[k] = axes[k], axes[0]
                    break
    return axes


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
    return type(x) is np.ndarray and x.size >= least and x.dtype.char in "fdFD" and x.dtype.isnative and x.ndim > 0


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

    def straight(x, N, axis):
        """From end to end by our own loops, or None."""
        axis, shape = axis % x.ndim, list(x.shape)
        shape[axis] = N = shape[axis] if N is None else N
        if not all(_core.has_fourier(N, real, x.ndim == 1, math.prod(shape) // N) for real in (True, False)) or not trusted("analytic", straight_agrees, x.size, WORTH):
            return None
        made = np.empty(shape, complex)
        return made if _core.fourier_analytic(x, axis, float(1 / np.longdouble(N)), made) else None

    def straight_agrees():
        r = np.random.default_rng(0)
        for x in (r.normal(size=(5, 90)), r.normal(size=(3, 96)), r.normal(size=1200)):
            made = np.empty(x.shape, complex)
            if not _core.fourier_analytic(x, x.ndim - 1, float(1 / np.longdouble(x.shape[-1])), made) or made.tobytes() != original(x).tobytes():
                return False
        return True

    def agrees():
        x = np.random.default_rng(0).normal(size=(17, 40)) - 1
        return all(original(x, N, axis).tobytes() == own(x, N, axis).tobytes() for N in (None, 21, 50) for axis in (0, 1, -1))

    def wrapper(x, N=None, axis=-1):
        if _large(x, MIN_LINE) and x.dtype.char == "d" and (N is None or type(N) is int and N > 0) and type(axis) is int and -x.ndim <= axis < x.ndim:
            found = straight(x, N, axis)
            if found is not None:
                return found
        if _large(x) and x.dtype.kind == "f" and x.ndim > 1 and (N is None or type(N) is int and N > 0):
            if type(axis) is int and -x.ndim <= axis < x.ndim and trusted("hilbert", agrees):
                if axis in (-1, 1) and spectra.fits(x):
                    return spectra.analytic(x, x.shape[1] if N is None else N)
                found = own(x, N, axis)
                if found is not None:
                    return found
        return original(x, N, axis)

    return wrapper


def _straight(b, a, x):
    """lfilter of a line without feedback: numpy's sums of products, a part of
    the line at a time; or None."""
    b, a = np.asarray(b), np.atleast_1d(a)
    if b.ndim != 1 or a.shape != (1,) or not 1 < b.size <= MOST_WEIGHTS or not all(v.dtype.kind in "biufc" and v.dtype.isnative and v.dtype.itemsize <= 16 for v in (b, a, x)):
        return None
    kind = np.result_type(b, a, x)
    if kind.char not in "fdFD" or not a[0] or not steady_products():
        return None
    b, x = np.array(b, dtype=kind), np.asarray(x, dtype=kind)
    b /= a.astype(kind)[0]
    made, before = np.empty(x.size, kind), b.size - 1

    def job(lo, hi):
        first = max(lo - before, 0)
        made[lo:hi] = np.convolve(b, x[first:hi])[lo - first : hi - first]

    return None if spread(job, x.size, 1 << 11, x.size * b.size >> 17) is None else made


def _lfilter(original):
    def wrapper(*args, **kwargs):
        if len(args) == 3 and type(args[2]) is np.ndarray and args[2].ndim == 1 and args[2].size >= MIN_STRAIGHT and np.size(args[1]) == 1 and (not kwargs or kwargs in ({"axis": 0}, {"axis": -1})):
            found = _straight(*args)
            if found is not None:
                return found
        return original(*args, **kwargs)

    return wrapper


def _spectrum(x, y, freqs, normalize, weights, floating_mean):
    """scipy's lombscargle, with the waves made and multiplied a few rows at a
    time on threads, and only what is summed up kept, in memory that is used
    again. The sums are BLAS's over the same arrays."""
    weights = np.ones_like(y) if weights is None else weights
    if not (np.all(weights >= 0) and np.sum(weights) > 0):
        return None
    weights = weights * (1.0 / weights.sum())
    x, y, weights = x.reshape(-1, 1), y.reshape(-1, 1), weights.reshape(-1, 1)
    freqs = freqs.reshape(1, -1)
    weights_y = weights * y
    cos, sin, square = (np.empty((x.size, freqs.size)) for _ in range(3))
    cross = np.empty_like(cos) if floating_mean else sin
    few = max(1, (1 << 14) // freqs.size)

    def before(first, last):
        for lo in range(first, last, few):
            hi = min(lo + few, last)
            at = freqs * x[lo:hi]
            c = np.cos(at, out=cos[lo:hi] if floating_mean else None)
            s = np.sin(at, out=sin[lo:hi] if floating_mean else at)
            np.multiply(c, c, out=square[lo:hi])
            np.multiply(c, s, out=cross[lo:hi])

    def after(first, last):
        for lo in range(first, last, few):
            hi = min(lo + few, last)
            at = freqs * x[lo:hi]
            at -= tau
            c = np.cos(at, out=cos[lo:hi])
            np.sin(at, out=sin[lo:hi])
            np.multiply(c, c, out=square[lo:hi])

    if spread(before, x.size) is None:
        return None
    Y = np.dot(weights.T, y)
    CC = np.dot(weights.T, square)
    SS = 1.0 - CC
    CS = np.dot(weights.T, cross)
    if floating_mean:
        C, S = np.dot(weights.T, cos), np.dot(weights.T, sin)
        CC -= C * C
        SS -= S * S
        CS -= C * S
    tau = 0.5 * np.arctan2(2.0 * CS, CC - SS)
    if spread(after, x.size) is None:
        return None
    YC, YS = np.dot(weights_y.T, cos), np.dot(weights_y.T, sin)
    CC = np.dot(weights.T, square)
    SS = 1.0 - CC
    if floating_mean:
        C, S = np.dot(weights.T, cos), np.dot(weights.T, sin)
        YC -= Y * C
        YS -= Y * S
        CC -= C * C
        SS -= S * S
    least = np.finfo(np.float64).epsneg
    CC[CC < least] = least
    SS[SS < least] = least
    a, b = YC / CC, YS / SS
    power = np.squeeze(2.0 * (a * YC + b * YS))
    if not normalize:
        power *= float(x.shape[0]) / 4.0
    else:
        YY = np.dot(weights_y.T, y)
        if floating_mean:
            YY -= Y * Y
        power *= 0.5 / np.squeeze(YY)
    return power


def _lombscargle(original):
    def agrees():
        r = np.random.default_rng(0)
        x, y, freqs, weights = np.sort(r.random(180)) * 50, r.normal(size=180), np.linspace(0.1, 9, 401), r.random(180)
        for normalize, w, mean in ((False, None, False), (True, weights, True)):
            if original(x, y, freqs, normalize=normalize, weights=w, floating_mean=mean).tobytes() != _spectrum(x, y, freqs, normalize, w, mean).tobytes():
                return False
        return True

    def wrapper(x, y, freqs, *args, **kwargs):
        lines = (x, y, freqs) if kwargs.get("weights") is None else (x, y, freqs, kwargs["weights"])
        if not args and set(kwargs) <= {"normalize", "weights", "floating_mean"} and all(type(v) is np.ndarray and v.ndim == 1 and v.dtype == np.float64 and v.dtype.isnative and v.flags.c_contiguous for v in lines):
            normalize, mean = kwargs.get("normalize", False), kwargs.get("floating_mean", False)
            normalize = {"power": False, "normalize": True}.get(normalize) if type(normalize) is str else normalize
            if type(normalize) is bool and type(mean) is bool and x.size == y.size == lines[-1 if len(lines) == 4 else 0].size and x.size * freqs.size >= MIN_WAVES and freqs.size > 1:
                if all(np.isfinite(v).all() for v in lines) and trusted("spectrum", agrees):
                    found = _spectrum(x, y, freqs, normalize, kwargs.get("weights"), mean)
                    if found is not None:
                        return found
        return original(x, y, freqs, *args, **kwargs)

    return wrapper


def _cosines(original):
    """Cosine and sine transforms over several axes: scipy's own threads."""

    def agrees():
        r = np.random.default_rng(0)
        for shape, axes in (((37, 60), None), ((37, 8), None), ((9, 5, 8, 11), (2, 3)), ((33, 121), (0,)), ((3, 254), (0, 1))):
            x = r.normal(size=shape)
            for kind in (1, 2, 3, 4):
                for y in (x, x.astype("f")):
                    one, more = (original(y, kind, axes=axes, workers=workers) for workers in (1, 5))
                    if one.tobytes() != more.tobytes():
                        return False
        return True

    def wrapper(x, type=2, s=None, axes=None, norm=None, overwrite_x=False, workers=None, orthogonalize=None):
        if X86 and workers is None and plain(x) and x.dtype.char in "fd" and x.ndim > 1 and x.size >= MIN_COSINES and _fft_helper.get_workers() == 1 and not split.in_worker():
            most = min(threads(), _workers(), x.size // MIN_COSINES * 2)
            if most > 1 and trusted(f"{original.__name__} {_workers()}", agrees, x.size, WORTH):
                try:
                    return original(x, type, s, axes, norm, False, most, orthogonalize)
                except RuntimeError:  # no threads to be had
                    pass
        return original(x, type, s, axes, norm, overwrite_x, workers, orthogonalize)

    return wrapper


def _maxima(original):
    def wrapper(x):
        found = _core.local_maxima(x) if type(x) is np.ndarray else None
        return original(x) if found is None else found

    return wrapper


def install():
    patch(_peak_finding, "_local_maxima_1d", _maxima)
    for module in (scipy.signal, _signaltools):
        patch(module, "hilbert", _hilbert)
        patch(module, "fftconvolve", spectra.fftconvolve)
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
    for module in (scipy.signal, _signaltools):
        patch(module, "lfilter", _lfilter)
    patch(scipy.signal, "lombscargle", _lombscargle)
    patch(_signaltools, "_sosfilt", _sosfilt)
    for name in ("lfilter_zi", "sosfilt_zi"):
        patch(_signaltools, name, _remembered)
    patch(_upfirdn, "_apply", _upfirdn_apply)
    put(_signaltools, "_sigtools", _Sigtools(_signaltools._sigtools))
    put(_fft, "pfft", _Fft(_fft.pfft))
    for name in ("dctn", "idctn", "dstn", "idstn"):
        patch(_duccfft, name, _cosines)

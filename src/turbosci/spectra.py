"""There and back: Fourier transforms of the rows of a matrix with more steps
around them. A few hundred rows at a time go through all of the steps, in arrays
that stay in the cache, so that no whole spectrum goes to memory and back.

As everywhere, scipy's C code gets whole groups of lines, and the lines left
over at the end in the way it takes them itself."""
from __future__ import annotations

import itertools
import math
import threading
import weakref

import numpy as np
import scipy.fft
import scipy.fft._duccfft.basic as _fft
import scipy.signal._signaltools as _signaltools
from turbonum import split

from . import _core
from ._common import trusted

# Lines that fill the vector registers of scipy's C code.
LANES = 16
MIN_SIZE = 1 << 18
# Numbers of lines for our own loops, and those worth the comparison.
MIN_LINE = 1 << 10
WORTH = 1 << 16
# Bytes of the spectra that are worked on together, at least.
SLAB = 1 << 24


def fits(*matrices) -> bool:
    """Whether they are worth it: large ones of real numbers of one kind."""
    kind = matrices[0].dtype if type(matrices[0]) is np.ndarray else None
    for x in matrices:
        if type(x) is not np.ndarray or x.ndim != 2 or not x.size or x.dtype.char not in "fd" or not x.dtype.isnative or x.dtype != kind:
            return False
    if max(x.size for x in matrices) < MIN_SIZE or split.in_worker() or scipy.fft.get_workers() != 1:
        return False
    return _fft.pfft.shares_lines()


def _slabs(n, line):
    """Ranges of n lines, for spectra of `line` bytes each."""
    step = LANES * _fft.pfft.most_workers()
    step *= max(1, SLAB // (step * line))
    return [(lo, min(lo + step, n)) for lo in range(0, n, step)]


def _complex(x):
    return np.result_type(x.dtype, "F")


def _groups(used, n):
    """How many of n lines to work on, so that the first `used` are right."""
    whole = n // LANES * LANES
    return n if used > whole else -(-used // LANES) * LANES


def _fusion():
    """Whether numpy rounds products of complex numbers once; None if neither
    way of our own is its."""
    for fused in (True, False):
        if trusted(f"product {fused}", lambda fused=fused: _product_agrees(fused)):
            return fused
    return None


def _product(a, b):
    """a *= b"""
    fused = _fusion()
    if fused is None:
        a[...] = a * b
    else:
        _core.product(a, b, fused)


def _same_product(a, b, fused) -> bool:
    expected = a * b
    return _core.product(a, b, fused) and a.tobytes() == expected.tobytes()


def _product_agrees(fused) -> bool:
    r = np.random.default_rng(0)
    for kind in ("D", "F"):
        for n in (1000, 7, 1):
            a, b = (r.normal(size=(2, 30, n)) + 1j * r.normal(size=(2, 30, n))).astype(kind)
            a[3], b[4], a[5] = np.nan, -np.nan, complex(0, -np.nan)
            if not _same_product(a, b, fused):
                return False
        # Of two NaN, whose sign stays? All cases, each at every place of a row.
        parts = np.array(list(itertools.product([1.5, np.nan, -np.nan], repeat=4)))
        for n in (1, 2, 3, 4, 9):
            at = (np.arange(len(parts))[:, None] + np.arange(n)) % len(parts)
            a, b = np.empty((2, len(parts), n), kind)
            a.real, a.imag, b.real, b.imag = np.moveaxis(parts[at], -1, 0)
            if not _same_product(a, b, fused):
                return False
    return True


def _forward(x, shape):
    """rfft of the rows of x within a matrix of a shape, zeros beyond x."""
    n, length = shape
    made = np.empty((n, length // 2 + 1), _complex(x))
    used, whole, held = _groups(len(x), n), n // LANES * LANES, None
    for lo, hi in _slabs(used, made.itemsize * made.shape[1]):
        if held is None:
            held = np.empty((hi - lo, length), x.dtype)
        rows = held[: hi - lo]
        if lo < len(x):
            _core.fill(rows, x[lo:hi])
        else:
            rows[:] = 0
        _fft.pfft.lines("r2c", rows, 1, made[lo:hi], True, 0)
    # The groups of nothing but zeros are all the same.
    if used < whole:
        zeros = np.zeros((LANES, length), x.dtype)
        _fft.pfft.lines("r2c", zeros, 1, made[used : used + LANES], True, 0)
        rest = made[used + LANES : whole]
        if len(rest) and (np.signbit(made[used].view(x.dtype)).any() or made[used].any() or not _core.fill(rest, np.zeros((1, 1), made.dtype))):
            rest[:] = made[used]
    if used < n and whole < n:
        _fft.pfft.lines("r2c", np.zeros((n - whole, length), x.dtype), 1, made[whole:], True, 0)
    return made


def _back(spectra, length, made, norm, factor=1.0):
    """irfft of rows of the given length; made gets the first numbers of the
    first of them."""
    used, held = _groups(len(made), len(spectra)), None
    for lo, hi in _slabs(used, spectra.itemsize * spectra.shape[1]):
        if held is None:
            held = np.empty((hi - lo, length), made.dtype)
        _fft.pfft.lines("c2r", spectra[lo:hi], 1, held[: hi - lo], length, False, norm)
        _core.scaled(made[lo:hi], held[: hi - lo], factor, made.nbytes)


def _convolve_rows(a, b, shape, fast):
    made, held = np.empty(shape, a.dtype), None
    for lo, hi in _slabs(len(a), _complex(a).itemsize * (fast // 2 + 1)):
        n = hi - lo
        if held is None:
            held = np.empty((n, fast), a.dtype)
            one, two = (np.empty((n, fast // 2 + 1), _complex(a)) for _ in range(2))
        for x, spectra in ((a, one), (b, two)):
            _core.fill(held[:n], x[lo:hi])
            _fft.pfft.lines("r2c", held[:n], 1, spectra[:n], True, 0)
        _product(one[:n], two[:n])
        _fft.pfft.lines("c2r", one[:n], 1, held[:n], fast, False, 2)
        _core.scaled(made[lo:hi], held[:n], 1.0, made.nbytes)
    return made


def _convolve_both(a, b, shape, fast):
    one, two = _forward(a, fast), _forward(b, fast)
    for lo, hi in _slabs(one.shape[1], one.itemsize * fast[0]):
        x, y = one[:, lo:hi], two[:, lo:hi]
        for spectra in (x, y):
            _fft.pfft.lines("c2c", spectra, 0, spectra, True, 0)
        _product(x, y)
        _fft.pfft.lines("c2c", x, 0, x, False, 0)
    made = np.empty(shape, a.dtype)
    _back(one, fast[1], made, 0, 1 / np.longdouble(fast[0] * fast[1]))
    return made


def _convolve(a, b, axes, shape):
    fast = [scipy.fft.next_fast_len(shape[axis], True) for axis in axes]
    if list(axes) == [1] and len(a) == len(b) == shape[0]:
        return _convolve_rows(a, b, shape, fast[0])
    return _convolve_both(a, b, shape, fast) if list(axes) == [0, 1] else None


def _doubles(*arrays) -> bool:
    return all(type(x) is np.ndarray and x.dtype == np.float64 and x.dtype.isnative and x.ndim and x.size for x in arrays)


def _own_line(a, b, axis, n, first, out):
    """The convolution along one axis by our own loops, or None."""
    fused = _fusion()
    if fused is None or not _core.fourier_convolve(a, b, axis, n, first, fused, float(1 / np.longdouble(n)), out):
        return None
    return out


def _lines_agree() -> bool:
    r = np.random.default_rng(0)
    for one, two in (((3, 70), (3, 51)), ((3, 70), (1, 51)), ((800,), (201,))):
        a, b = r.normal(size=one), r.normal(size=two)
        n = scipy.fft.next_fast_len(one[-1] + two[-1] - 1, True)
        made = scipy.fft.irfft(scipy.fft.rfft(a, n) * scipy.fft.rfft(b, n), n)
        own = _own_line(a, b, a.ndim - 1, n, 0, np.empty((*one[:-1], n)))
        if own is None or own.tobytes() != made.tobytes():
            return False
    return True


def fftconvolve(original):
    """Along one axis, straight to the part that is asked for."""

    def own(in1, in2, mode, axes):
        try:
            a, b, axes = _signaltools._init_freq_conv_axes(in1, in2, mode, axes, sorted_axes=False)
        except Exception:
            return None  # scipy tells
        if len(axes) != 1:
            return None
        axis, full = int(axes[0]), [max(m, n) for m, n in zip(a.shape, b.shape)]
        full[axis] = a.shape[axis] + b.shape[axis] - 1
        shape = full
        if mode == "same":
            shape = list(a.shape)
        elif mode == "valid":
            shape = [*full]
            shape[axis] = a.shape[axis] - b.shape[axis] + 1
        if any(m != n for k, (m, n) in enumerate(zip(shape, full)) if k != axis) or not 0 < shape[axis] <= full[axis]:
            return None
        n = scipy.fft.next_fast_len(full[axis], True)
        if not _core.has_fourier(n, True, a.ndim == 1, math.prod(shape) // shape[axis]) or not trusted("lines", _lines_agree, a.size, WORTH):
            return None
        return _own_line(a, b, axis, n, (full[axis] - shape[axis]) // 2, np.empty(shape))

    def wrapper(in1, in2, mode="full", axes=None):
        if _doubles(in1, in2) and in1.ndim == in2.ndim and max(in1.size, in2.size) >= MIN_LINE and type(mode) is str and mode in ("full", "same", "valid"):
            made = own(in1, in2, mode, axes)
            if made is not None:
                return made
        return original(in1, in2, mode, axes)

    return wrapper


_last = threading.local()


def freq_domain_conv(original):
    def agrees():
        r = np.random.default_rng(0)
        for one, two, axes, shape in (((70, 90), (70, 20), [1], [70, 109]), ((90, 70), (20, 33), [0, 1], [109, 102])):
            a, b = r.normal(size=one), r.normal(size=two)
            if original(np, a, b, axes, shape, True).tobytes() != _convolve(a, b, axes, shape).tobytes():
                return False
        return True

    def wrapper(xp, in1, in2, axes, shape, calc_fast_len=False):
        if calc_fast_len and fits(in1, in2) and trusted("convolve", agrees):
            made = _convolve(in1, in2, axes, shape)
            if made is not None:
                _last.made = weakref.ref(made)
                return made
        if not calc_fast_len and len(axes) == len(shape) == 1 and _doubles(in1, in2) and in1.ndim == in2.ndim and max(in1.size, in2.size) >= MIN_LINE:
            # Pieces of a long line against a short one.
            axis, n = int(axes[0]) % in1.ndim, int(shape[0])
            whole = [n if k == axis else max(sizes) for k, sizes in enumerate(zip(in1.shape, in2.shape))]
            if _core.has_fourier(n, True, in1.ndim == 1, math.prod(whole) // n) and trusted("lines", _lines_agree, in1.size, WORTH):
                made = _own_line(in1, in2, axis, n, 0, np.empty(whole))
                if made is not None:
                    return made
        return original(xp, in1, in2, axes, shape, calc_fast_len)

    return wrapper


def is_new(x) -> bool:
    """Whether x is the convolution that this thread made last, once: it needs
    no copy to have memory of its own."""
    made = getattr(_last, "made", None)
    _last.made = None
    return made is not None and made() is x


def analytic(x, length):
    """hilbert of the rows."""
    n, kind = len(x), _complex(x)
    made, held = np.empty((n, length), kind), None
    for lo, hi in _slabs(n, kind.itemsize * length):
        if held is None:
            held = np.empty((hi - lo, length), kind)
            real = np.empty((hi - lo, length), x.dtype) if length != x.shape[1] else None
        rows, spectra = x[lo:hi], held[: hi - lo]
        if real is not None:
            _core.fill(real[: hi - lo], rows)
            rows = real[: hi - lo]
        _fft.pfft.lines("c2c", rows, 1, spectra, True, 0)
        # Past zero twice the positive frequencies, and no negative ones.
        _core.one_sided(spectra, 1, (length + 1) // 2, length // 2 + 1)
        _fft.pfft.lines("c2c", spectra, 1, made[lo:hi], False, 2)
    return made


def irfft(original):
    """irfft of the rows of real numbers, which become complex."""

    def own(x):
        length = 2 * (x.shape[1] - 1)
        made, held = np.empty((len(x), length), x.dtype), None
        for lo, hi in _slabs(len(x), _complex(x).itemsize * x.shape[1]):
            if held is None:
                held = np.empty((hi - lo, x.shape[1]), _complex(x))
            _core.fill(held[: hi - lo], x[lo:hi])
            _fft.pfft.lines("c2r", held[: hi - lo], 1, made[lo:hi], length, False, 2)
        return made

    def agrees():
        x = np.random.default_rng(0).normal(size=(70, 90))
        return original(x).tobytes() == own(x).tobytes()

    def wrapper(x, n=None, axis=-1, norm=None, overwrite_x=False, workers=None, *, plan=None):
        if n is None and norm in (None, "backward") and workers is None and plan is None and type(axis) is int and axis in (-1, 1):
            if fits(x) and x.shape[1] > 1 and trusted("irfft", agrees):
                return own(x)
        return original(x, n, axis, norm, overwrite_x, workers, plan=plan)

    return wrapper

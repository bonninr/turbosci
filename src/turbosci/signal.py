"""Filters over channels, and Fourier transforms."""
from __future__ import annotations

import numpy as np
import scipy.fft._duccfft.basic as _fft
import scipy.signal
import scipy.signal._signaltools as _signaltools
import scipy.signal._upfirdn as _upfirdn
from turbonum import split, threads

from ._common import MIN_ITEMS, Module, other_axis, patch, plain, put

LANES = 16
MIN_FFT = 1 << 18


def _channels(original):
    """lfilter(b, a, x), sosfilt(sos, x) and the like without a state."""
    before = {"lfilter": 2, "filtfilt": 2, "sosfilt": 1, "sosfiltfilt": 1}[original.__name__]

    def wrapper(*args, **kwargs):
        if len(args) in (before + 1, before + 2) and set(kwargs) <= ({"axis"} if len(args) == before + 1 else set()):
            x, axis = args[before], args[before + 1] if len(args) == before + 2 else kwargs.get("axis", -1)
            other = other_axis(x, axis)
            if other is not None:
                axis %= x.ndim
                found = split.rows(lambda part: original(*args[:before], part, axis=axis), x, other)
                if found is not None:
                    return found
        return original(*args, **kwargs)

    return wrapper


def _upfirdn_apply(original):
    def wrapper(x, h, out, up, down, axis, mode, cval):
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


class _Sigtools(Module):
    def _medfilt2d(self, image, size):
        """Rows with those around them; past the edges there are zeros."""
        function = self._original._medfilt2d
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
        lines = input.shape[1 - axis]
        ranges = [(lo * LANES, hi * LANES) for lo, hi in split.bounds(lines // LANES)]
        ranges[-1] = ranges[-1][0], lines

        def job(lo, hi):
            part = (slice(None),) * (1 - axis) + (slice(lo, hi),)
            function(input[part], (axis,), *after, output[part], 1)

        if split.pieces(job, ranges) is None:
            function(input, (axis,), *after, output, 1)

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
        return self._original.c2r(input, axes, length, forward, norm, out, workers)


def install():
    for name in ("lfilter", "filtfilt", "sosfilt", "sosfiltfilt"):
        patch(scipy.signal, name, _channels)
        patch(_signaltools, name, _channels)  # as decimate and others call it
    patch(_upfirdn, "_apply", _upfirdn_apply)
    put(_signaltools, "_sigtools", _Sigtools(_signaltools._sigtools))
    put(_fft, "pfft", _Fft(_fft.pfft))

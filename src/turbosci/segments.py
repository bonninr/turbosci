"""Spectra of the segments of a signal: welch, csd, periodogram, spectrogram,
stft and ShortTimeFFT."""
from __future__ import annotations

import builtins
import sys
import warnings

import numpy as np
import scipy.fft
import scipy.signal
import scipy.signal._short_time_fft as _short_time_fft
import scipy.signal._spectral_py as _spectral_py

from . import _core
from ._common import patch, put, trusted

# Numbers of all segments that are worth our own way.
MIN_SEGMENTS = 1 << 12
WORTH = 1 << 16

# What to make of the spectra.
NUMBERS, SQUARES, SCALED_NUMBERS, SCALED_SQUARES, AVERAGES = range(5)


def _fits(x, window, n, count, alone=False) -> bool:
    """Whether they are real signals and a window of double precision, and
    `count` segments of each signal are worth it."""
    return (
        all(type(a) is np.ndarray and a.dtype == np.float64 and a.dtype.isnative for a in (x, window))
        and window.ndim == 1
        and 0 < len(window) <= n
        and _core.has_segments(n, alone, count * (x.size // x.shape[-1]))
    )


def _agrees() -> bool:
    """Our own way against scipy's, which finds itself without our patches."""
    r = np.random.default_rng(0)
    for shape, w, step, n in (((900,), 128, 50, 128), ((3, 700), 45, 45, 60)):
        x, window = r.normal(size=shape) + 1, r.random(w)
        cut = np.lib.stride_tricks.sliding_window_view(x, w, axis=-1)[..., ::step, :]
        expected = scipy.fft.rfft((cut - np.mean(cut, axis=-1, keepdims=True)) * window, n)
        for made, wanted in ((NUMBERS, np.moveaxis(expected, -1, -2)), (SQUARES, np.moveaxis(expected.real**2 + expected.imag**2, -1, -2))):
            out = np.empty(wanted.shape, wanted.dtype)
            if not _core.fourier_segments(x, window, step, n, True, True, made, False, 1.0, out) or out.tobytes() != wanted.tobytes():
                return False
    return True


def _squares_agree(fused) -> bool:
    r = np.random.default_rng(0)
    x, window = r.normal(size=(2, 4000)), r.random(100)
    expected = scipy.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, 100, axis=-1)[..., ::50, :] * window)
    expected = np.conjugate(expected) * expected
    expected *= 0.3
    expected[..., 1:-1] *= 2
    out = np.empty_like(expected)
    return _core.fourier_segments(x, window, 50, 100, False, True, SCALED_SQUARES, fused, 0.3, out) and out.real.tobytes() == expected.real.tobytes()


def _worth(x, w, count) -> bool:
    size = x.size // x.shape[-1] * w * count
    return size >= MIN_SEGMENTS and trusted("segments", _agrees, size, WORTH)


def _slices(self, x, detr, p0, p1, k_offset, padding, axis, made):
    """All slices of a ShortTimeFFT at once, or None where scipy is to do it."""
    if type(self) is not _short_time_fft.ShortTimeFFT or type(x) is not np.ndarray or not (detr is None or type(detr) is str and detr == "constant"):
        return None
    if self.fft_mode != "onesided" or self.phase_shift is not None or type(axis) is not int or not -x.ndim <= axis < x.ndim:
        return None
    n, w = x.shape[axis], self.m_num
    if n < w - self.m_num_mid or x.size < MIN_SEGMENTS or x.dtype != np.float64:
        return None
    p0, p1 = self.p_range(n, p0, p1)
    count = p1 - p0
    if x.ndim > 1:
        x = np.moveaxis(x, axis, -1)
    if not _fits(x, self.win, self.mfft, count, x.ndim == 1):
        return None
    first = p0 * self.hop - self.m_num_mid + k_offset
    if not _worth(x, w, count):
        return None
    # scipy pads x to a new array, whose axes keep the order of a Fortran one.
    by_blocks = not x.flags.fnc
    if first >= 0 and first + (count - 1) * self.hop + w <= n:
        x = x[..., first:]
    elif padding == "zeros":
        last = first + count * self.hop + w
        x = np.pad(x[..., max(first, 0) : min(last, n)], [(0, 0)] * (x.ndim - 1) + [(-min(first, 0), max(last - n, 0))])
    else:
        return None
    if made == AVERAGES:
        out = np.empty((*x.shape[:-1], self.f_pts), complex)
        if not _core.fourier_segments(x, self.win, int(self.hop), int(self.mfft), detr is not None, by_blocks, made, False, 1.0, out, count):
            return None
        return np.moveaxis(out.real, -1, axis) if x.ndim > 1 else out.real
    out = np.empty((*x.shape[:-1], self.f_pts, count), float if made == SQUARES else complex)
    if not _core.fourier_segments(x, self.win, int(self.hop), int(self.mfft), detr is not None, by_blocks, made, False, 1.0, out):
        return None
    return np.moveaxis(out, -2, axis if axis >= 0 else axis - 1) if x.ndim > 1 else out


def _stft_detrend(original):
    def stft_detrend(self, x, detr, p0=None, p1=None, *, k_offset=0, padding="zeros", axis=-1):
        found = _slices(self, x, detr, p0, p1, k_offset, padding, axis, NUMBERS)
        return original(self, x, detr, p0, p1, k_offset=k_offset, padding=padding, axis=axis) if found is None else found

    return stft_detrend


def _spectrogram(original):
    def spectrogram(self, x, y=None, detr=None, *, p0=None, p1=None, k_offset=0, padding="zeros", axis=-1):
        if y is None or y is x:
            found = _slices(self, x, detr, p0, p1, k_offset, padding, axis, SQUARES)
            if found is not None:
                return found
        return original(self, x, y, detr, p0=p0, p1=p1, k_offset=k_offset, padding=padding, axis=axis)

    return spectrogram


def _told(original, *args, **kwargs):
    """original(...) from a wrapper. A warning that is to point some calls up
    points two too few: this function and the wrapper come in between."""
    seen = []
    try:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            return original(*args, **kwargs)
    finally:  # also before an error
        for one in seen:
            frame, level = sys._getframe(1), 2
            while frame is not None and (frame.f_code.co_filename, frame.f_lineno) != (one.filename, one.lineno):
                frame, level = frame.f_back, level + 1
            if frame is None and one.filename != __file__:
                warnings.warn_explicit(one.message, one.category, one.filename, one.lineno)
            else:
                warnings.warn(one.message, one.category, stacklevel=3 if frame is None else level + 2)


def _silent(x, y, window, nperseg, axis) -> bool:
    """Whether scipy has nothing to say about these: real signals that are as
    long as a segment."""
    if any(type(a) is not np.ndarray or a.dtype.kind not in "biuf" for a in (x, y)) or type(axis) is not int or not -x.ndim <= axis < x.ndim:
        return False
    size = (256 if nperseg is None else nperseg) if isinstance(window, (str, tuple)) else 0
    return type(size) is int and size <= x.shape[axis]


def _sum(x, /, start=0):
    """Python's sum, with a loop of our own for the numbers of a window."""
    if type(x) is np.ndarray and x.ndim == 1 and x.dtype == np.float64 and x.size and type(start) is int and start == 0:
        made = np.float64(_core.plain_sum(np.ascontiguousarray(x)))
        if np.isfinite(made):
            return made
    return builtins.sum(x, start)


def _all(x, /):
    if type(x) is np.ndarray and x.ndim == 1 and x.size > 64 and x.dtype == bool and x[0]:
        return bool(x.all())
    return builtins.all(x)


def _csd(original):
    """welch, that is csd of a real signal with itself, and the mean over all
    segments."""

    def own(x, fs, window, nperseg, noverlap, nfft, detrend, scaling, axis):
        n = x.shape[axis]
        if type(window) in (str, tuple):
            nperseg = 256 if nperseg is None else nperseg
            if type(nperseg) is not int or not 1 < nperseg <= n:
                return None
            win = _spectral_py.get_window(window, nperseg)
        elif type(window) is np.ndarray and window.ndim == 1:
            win, nperseg = window, len(window) if nperseg is None else nperseg
        else:
            return None
        nfft = nperseg if nfft is None else nfft
        noverlap = nperseg // 2 if noverlap is None else noverlap
        if any(type(k) is not int for k in (nperseg, nfft, noverlap)) or nperseg != len(win) or not 1 < nperseg <= min(n, nfft) or not 0 <= noverlap < nperseg:
            return None
        count = (n - noverlap) // (nperseg - noverlap)
        if not _fits(x, win, nfft, count, x.ndim == 1) or not _worth(x, nperseg, count):
            return None
        slices = _short_time_fft.ShortTimeFFT(win, nperseg - noverlap, fs, fft_mode="onesided", mfft=nfft, scale_to={"spectrum": "magnitude", "density": "psd"}[scaling], phase_shift=None)
        found = _slices(slices, x, None if detrend is False else detrend, 0, count, nperseg // 2, "zeros", axis, AVERAGES)
        return None if found is None else (slices.f, found)

    def csd(x, y, fs=1.0, window="hann_periodic", nperseg=None, noverlap=None, nfft=None, detrend="constant", return_onesided=True, scaling="density", axis=-1, average="mean"):
        if y is x and type(x) is np.ndarray and x.dtype == np.float64 and x.ndim and x.size >= MIN_SEGMENTS and type(axis) is int and -x.ndim <= axis < x.ndim:
            known = (detrend is False or type(detrend) is str and detrend == "constant") and return_onesided is True and type(scaling) is str and scaling in ("density", "spectrum")
            if known and type(average) is str and average == "mean" and type(fs) in (int, float) and fs > 0:
                found = own(x, fs, window, nperseg, noverlap, nfft, detrend, scaling, axis)
                if found is not None:
                    return found
        if _silent(x, y, window, nperseg, axis):
            return original(x, y, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average)
        return _told(original, x, y, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, average)

    return csd


def _helper(original):
    """The function behind spectrogram and stft, for one real signal."""

    def own(x, fs, window, nperseg, noverlap, nfft, detrend, scaling, axis, mode, boundary, padded):
        if x.ndim > 1:
            x = np.moveaxis(x, axis, -1)
        if type(window) not in (str, tuple) and type(window) is not np.ndarray:
            return None
        if type(nperseg) is not int and nperseg is not None or nperseg is None and type(window) is not np.ndarray:
            return None
        if nperseg is not None and not 0 < nperseg <= x.shape[-1]:
            return None
        win, nperseg = _spectral_py._triage_segments(window, nperseg, input_length=x.shape[-1])
        nfft = nperseg if nfft is None else nfft
        noverlap = nperseg // 2 if noverlap is None else noverlap
        if type(nfft) is not int or type(noverlap) is not int or not 0 <= noverlap < nperseg <= nfft or nperseg < 2:
            return None
        step = nperseg - noverlap
        count = (x.shape[-1] - noverlap) // step
        if not _fits(x, win, nfft, count) or not _worth(x, nperseg, count):
            return None
        if boundary is not None:
            if boundary != "zeros":
                return None
            zeros = np.zeros((*x.shape[:-1], nperseg // 2))
            x = np.concatenate((zeros, x, zeros), axis=-1)
        if padded:
            more = (-(x.shape[-1] - nperseg) % step) % nperseg
            if more or not x.flags.c_contiguous:
                x = np.concatenate((x, np.zeros((*x.shape[:-1], more))), axis=-1)
        if x.ndim > 1 and not x.flags.c_contiguous:
            return None  # sums over segments go in another order
        fused = next((fused for fused in (True, False) if trusted(f"squares {fused}", lambda fused=fused: _squares_agree(fused))), None)
        if fused is None:
            return None
        scale = 1.0 / (fs * (win * win).sum()) if scaling == "density" else 1.0 / win.sum() ** 2
        if mode == "stft":
            scale = np.sqrt(scale)
        out = np.empty((*x.shape[:-1], (x.shape[-1] - noverlap) // step, nfft // 2 + 1), complex)
        kind = SCALED_NUMBERS if mode == "stft" else SCALED_SQUARES
        if not np.isfinite(scale) or not _core.fourier_segments(x, win, step, nfft, bool(detrend), True, kind, fused, float(scale), out):
            return None
        time = np.arange(nperseg / 2, x.shape[-1] - nperseg / 2 + 1, nperseg - noverlap) / float(fs)
        if boundary is not None:
            time -= (nperseg / 2) / fs
        result = out if mode == "stft" else out.real
        return scipy.fft.rfftfreq(nfft, 1 / fs), time, np.moveaxis(result, -1, axis - 1 if axis < 0 else axis)

    def _spectral_helper(x, y, fs=1.0, window="hann", nperseg=None, noverlap=None, nfft=None, detrend="constant", return_onesided=True, scaling="density", axis=-1, mode="psd", boundary=None, padded=False):
        if y is x and type(x) is np.ndarray and x.dtype == np.float64 and x.ndim and x.size >= MIN_SEGMENTS and type(axis) is int and -x.ndim <= axis < x.ndim:
            known = (detrend is False or type(detrend) is str and detrend == "constant") and return_onesided is True and scaling in ("density", "spectrum") and mode in ("psd", "stft")
            if known and type(fs) in (int, float) and fs > 0:
                found = own(x, fs, window, nperseg, noverlap, nfft, detrend, scaling, axis, mode, boundary, padded)
                if found is not None:
                    return found
        if _silent(x, y, window, nperseg, axis):
            return original(x, y, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, mode, boundary, padded)
        return _told(original, x, y, fs, window, nperseg, noverlap, nfft, detrend, return_onesided, scaling, axis, mode, boundary, padded)

    return _spectral_helper


def install():
    put(_short_time_fft, "sum", _sum)
    put(_short_time_fft, "all", _all)
    for module in (scipy.signal, _spectral_py):
        patch(module, "csd", _csd)
    patch(_short_time_fft.ShortTimeFFT, "stft_detrend", _stft_detrend)
    patch(_short_time_fft.ShortTimeFFT, "spectrogram", _spectrogram)
    patch(_spectral_py, "_spectral_helper", _helper)

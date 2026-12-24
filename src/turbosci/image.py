"""Filters, interpolation and morphology of scipy.ndimage."""
from __future__ import annotations

import numpy as np
import scipy.ndimage._filters as _filters
import scipy.ndimage._interpolation as _interpolation
import scipy.ndimage._morphology as _morphology
from turbonum import split, threads

from ._common import MIN_ITEMS, Module, plain, put, spread

# Items times what is read for each of them.
MIN_READS = 1 << 20
MIN_POINTS = 1 << 18
MIN_ROW = 1 << 6


class _Image(Module):
    """scipy's C module. Its functions write into an array they are given."""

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
                if spread(job, input.shape[other], most=input.size // MIN_ITEMS) is not None:
                    return None
        return function(input, *before, axis, output, *after)

    def correlate1d(self, input, weights, axis, output, *after):
        return self._lines(self._original.correlate1d, input, (weights,), axis, output, after)

    def uniform_filter1d(self, input, size, axis, output, *after):
        return self._lines(self._original.uniform_filter1d, input, (size,), axis, output, after)

    def min_or_max_filter1d(self, input, size, axis, output, *after):
        return self._lines(self._original.min_or_max_filter1d, input, (size,), axis, output, after)

    def spline_filter1d(self, input, order, axis, output, mode):
        return self._lines(self._original.spline_filter1d, input, (order,), axis, output, (mode,))

    def _rows(self, run, input, footprint, output, mode, least=MIN_READS):
        """run(input rows, output rows, slice of rows) for rows with those
        around them that the footprint reaches. False if left undone."""
        if input.ndim < 2 or input.size < MIN_ITEMS or input.size * footprint.size < least:
            return False
        if not _local_mode(mode) or np.may_share_memory(input, output):
            return False
        if input.shape != output.shape or np.may_share_memory(footprint, output):
            return False
        n, reach = input.shape[0], footprint.shape[0] + 1

        def job(lo, hi):
            first, last = max(lo - reach, 0), min(hi + reach, n)
            made = np.empty((last - first, *output.shape[1:]), dtype=output.dtype)
            run(input[first:last], made, slice(first, last))
            output[lo:hi] = made[lo - first : hi - first]

        return split.pieces(job, split.bounds(n, n // (4 * reach))) is not None

    def rank_filter(self, input, rank, footprint, output, mode, cval, origins):
        function = self._original.rank_filter
        run = lambda x, made, _: function(x, rank, footprint, made, mode, cval, origins)
        if not self._rows(run, input, footprint, output, mode, MIN_ITEMS):
            return function(input, rank, footprint, output, mode, cval, origins)

    def correlate(self, input, weights, output, mode, cval, origins):
        function = self._original.correlate
        run = lambda x, made, _: function(x, weights, made, mode, cval, origins)
        if not self._rows(run, input, weights, output, mode):
            return function(input, weights, output, mode, cval, origins)

    def min_or_max_filter(self, input, footprint, structure, output, mode, cval, origins, minimum):
        function = self._original.min_or_max_filter
        run = lambda x, made, _: function(x, footprint, structure, made, mode, cval, origins, minimum)
        if not self._rows(run, input, footprint, output, mode):
            return function(input, footprint, structure, output, mode, cval, origins, minimum)

    def binary_erosion(self, input, structure, mask, output, border, origins, invert, center, coordinates):
        """One pass. Passes that keep a list of changed places are scipy's."""
        function = self._original.binary_erosion

        def run(x, made, rows):
            function(x, structure, None if mask is None else mask[rows], made, border, origins, invert, center, 0)

        apart = mask is None or not np.may_share_memory(mask, output)
        if not coordinates and apart and self._rows(run, input, structure, output, _CONSTANT):
            changed = split.pieces(lambda lo, hi: bool(np.any((input[lo:hi] != 0) != (output[lo:hi] != 0))), split.bounds(len(input)))
            return int(any(changed) if changed is not None else np.any((input != 0) != (output != 0)))
        return function(input, structure, mask, output, border, origins, invert, center, coordinates)

    def geometric_transform(self, input, mapping, coordinates, matrix, shift, output, order, mode, cval, *after):
        """Every point of the output for itself."""
        function = self._original.geometric_transform
        if mapping is None and output.size * (order + 1) ** input.ndim >= MIN_POINTS and not np.may_share_memory(input, output):
            if coordinates is not None:
                axis = 0 if len(output) >= 2 * threads() else max(range(output.ndim), key=lambda i: output.shape[i])

                def job(lo, hi):
                    part = (*(slice(None),) * axis, slice(lo, hi))
                    function(input, None, coordinates[(slice(None), *part)], None, None, output[part], order, mode, cval, *after)

                ranges = [] if np.may_share_memory(coordinates, output) else split.bounds(output.shape[axis])
            else:

                def job(lo, hi):
                    for row in range(lo, hi):
                        function(input, None, None, matrix, shift + row * matrix[:, 0], output[row : row + 1], order, mode, cval, *after)

                # A place is shift + row * matrix[:, 0] + column * matrix[:, 1]
                # and so on, summed in this order, so the first two terms can
                # stand for a row. A row has to be worth a call.
                fits = matrix.shape == (input.ndim, output.ndim) and shift.shape == (input.ndim,)
                fits = fits and plain(input) and input.flags.aligned and output.size >= MIN_ROW * len(output)
                fits = fits and np.isfinite(matrix).all() and np.isfinite(shift).all()
                ranges = split.bounds(len(output)) if fits else []
            if split.pieces(job, ranges) is not None:
                return None
        return function(input, mapping, coordinates, matrix, shift, output, order, mode, cval, *after)

    def zoom_shift(self, input, zoom, shift, output, order, mode, cval, *after):
        """The shift is added to the row number first, so it can stand for the
        rows before a part, along an axis where that sum is exact."""
        function = self._original.zoom_shift
        if output.size * (order + 1) ** input.ndim >= MIN_POINTS and not np.may_share_memory(input, output) and input.ndim == output.ndim:
            start = np.zeros(output.ndim) if shift is None else shift
            for axis in sorted(range(output.ndim), key=lambda i: output.shape[i] < 2 * threads()):
                ranges = split.bounds(output.shape[axis])
                if len(ranges) < 2 or not _exact(start[axis], ranges):
                    continue
                head = (slice(None),) * axis

                def job(lo, hi):
                    moved = start.copy()
                    moved[axis] += lo
                    function(input, zoom, moved, output[(*head, slice(lo, hi))], order, mode, cval, *after)

                if split.pieces(job, ranges) is not None:
                    return None
                break
        return function(input, zoom, shift, output, order, mode, cval, *after)


class _Support(Module):
    """Filters write all of their output, so it need not be cleared first."""

    def _get_output(self, output, input, shape=None, complex_output=False):
        if output is None and not complex_output and plain(input) and input.size >= MIN_ITEMS:
            return np.empty(input.shape if shape is None else shape, dtype=input.dtype)
        return self._original._get_output(output, input, shape, complex_output)


def _exact(start, ranges) -> bool:
    """Whether i + start is (i - lo) + (start + lo) for all i of each range."""
    index = np.arange(ranges[-1][1], dtype=float)
    return all(np.array_equal(index[: hi - lo] + (start + lo), index[lo:hi] + start) for lo, hi in ranges)


def _finite_job(input, output) -> bool:
    """Whether a filter in place cannot fail half way: the same plain array."""
    return plain(input) and plain(output) and input.dtype == output.dtype


_LOCAL = {_filters._ni_support._extend_mode_to_code(m) for m in ("reflect", "constant", "nearest", "mirror")}
_CONSTANT = _filters._ni_support._extend_mode_to_code("constant")


def _local_mode(mode) -> bool:
    """Whether rows past the edge come from rows near that edge."""
    return all(m in _LOCAL for m in (mode if isinstance(mode, (list, tuple)) else [mode]))


def install():
    image = _Image(_filters._nd_image)
    for module in (_filters, _interpolation, _morphology):
        put(module, "_nd_image", image)
    for module in (_filters, _interpolation):
        put(module, "_ni_support", _Support(module._ni_support))

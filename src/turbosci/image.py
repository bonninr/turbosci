"""Filters, interpolation and morphology of scipy.ndimage."""
from __future__ import annotations

import itertools
import threading
from fractions import Fraction

import numpy as np
import scipy.ndimage
import scipy.ndimage._filters as _filters
import scipy.ndimage._interpolation as _interpolation
import scipy.ndimage._morphology as _morphology
from turbonum import split, threads

from . import _core
from ._common import MIN_ITEMS, Module, patch, plain, put, spread_onto, trusted

# Items times what is read for each of them.
MIN_READS = 1 << 20
MIN_POINTS = 1 << 18
MIN_ROW = 1 << 6
# Items worth the way to our own loops, those of filters along an axis, and the
# comparison before their first use.
MIN_OWN = 1 << 10
MIN_LINES = 1 << 12
WORTH = 1 << 16
# Of the splines of each order, as scipy.ndimage has them.
_POLES = {
    2: [-0.171572875253809902396622551580603843],
    3: [-0.267949192431122706472553658494127633],
    4: [-0.361341225900220177092212841325675255, -0.013725429297339121360331226939128204],
    5: [-0.430575347099973791851434783493520110, -0.043096288203264653822712376822550182],
}


def _own(x) -> bool:
    """Whether the loops of csrc/image.cpp may take this array."""
    return type(x) is np.ndarray and x.size >= MIN_OWN and x.dtype.char in "df" and x.flags.c_contiguous


def _one_mode(mode):
    """The mode of all axes, or None."""
    if isinstance(mode, (list, tuple)):
        return mode[0] if mode and all(m == mode[0] for m in mode) else None
    return mode


def _agrees(run, combinations, order=False) -> bool:
    """run(x, own, *combination) with our loops and scipy's."""
    x = np.random.default_rng(0).normal(size=(18, 75))
    given = [x]
    if order:
        # Which of two zeros and what of a NaN such a filter keeps depends on
        # the instructions that a compiler chose for scipy.
        given += [np.round(x), np.where(x > 2, np.nan, x)]
    turn = itertools.cycle("dfdfdffdfdf")  # both types with every setting
    for x, chosen in itertools.product(given, combinations):
        x = x.astype(next(turn))
        expected, found = (run(x, own, *chosen) for own in (False, True))
        if found is None and np.isnan(x).any():  # our loops may leave these to scipy
            continue
        if found is None or expected.dtype != found.dtype or expected.tobytes() != found.tobytes():
            return False
    return True


# In a thread: None, or () while a filter may wait for the next one, or that filter.
_waiting = threading.local()


class _Image(Module):
    """scipy's C module. Its functions write into an array they are given."""

    def _alone(self, name, kind, given, x, axis, output, mode, value, origin, *last):
        """A filter along one axis with our own loops. False if left undone."""
        waiting = getattr(_waiting, "filter", None)
        if waiting:
            _waiting.filter = ()
        if x.size < MIN_LINES or not _own(x) or type(output) is not np.ndarray or output.dtype != x.dtype:
            self._catch_up(waiting)
            return False
        function = getattr(self._original, name)

        def run(x, own, size, axis, mode):
            given = size
            if kind == "correlate":
                given = np.random.default_rng(size).normal(size=size)
                given += {5: given, 3: -given}.get(size, 0 * given)[::-1]
            out = np.empty_like(x)
            if own:
                return out if _core.image_filter1d(x, _given(kind, given, mode, 0.5, 0), axis, out) else None
            function(x, given, axis, out, mode, 0.5, 0, *last)
            return out

        settings = (3, 0, 2), (4, 1, 4), (5, 0, 4), (11, 1, 2), (3, 1, 2), (5, 1, 4), (11, 0, 2)
        if not trusted(f"{name} {kind}", lambda: _agrees(run, settings, order=kind in ("minimum", "maximum")), x.size, WORTH):
            self._catch_up(waiting)
            return False
        step = _given(kind, given, mode, value, origin)
        if waiting:
            before, start, made, first, _ = waiting
            if x is output is made and axis == 1 - first and _core.image_filter_both(start, before, first, step, made):
                return True
            self._catch_up(waiting)
        elif waiting is not None and x.ndim == 2 and axis in (0, 1) and x.shape == output.shape and not np.may_share_memory(x, output):
            _waiting.filter = step, x, output, axis, (name, given, mode, value, origin, *last)
            return True
        return _core.image_filter1d(x, step, axis, output)

    def _catch_up(self, waiting):
        """The first of two filters after all, on its own."""
        if waiting:
            step, x, output, axis, (name, given, *after) = waiting
            if not _core.image_filter1d(x, step, axis, output):
                self._lines(getattr(self._original, name), x, (given,), axis, output, after)

    def in_one_go(self, function):
        """For filters that call one along each axis and do nothing else with
        the arrays in between: the first one waits for the second."""

        def wrapper(*args, **kwargs):
            small = args and type(args[0]) is np.ndarray and args[0].size < MIN_LINES
            if small or getattr(_waiting, "filter", None) is not None:
                return function(*args, **kwargs)
            _waiting.filter = ()
            try:
                return function(*args, **kwargs)
            finally:
                waiting, _waiting.filter = _waiting.filter, None
                self._catch_up(waiting)

        return wrapper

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
                if spread_onto(job, input, output, input.shape[other], most=input.size // MIN_ITEMS) is not None:
                    return None
        return function(input, *before, axis, output, *after)

    def correlate1d(self, input, weights, axis, output, *after):
        if input.size < MIN_LINES and getattr(_waiting, "filter", None) is None:
            return self._original.correlate1d(input, weights, axis, output, *after)
        if len(after) == 3 and self._alone("correlate1d", "correlate", weights, input, axis, output, *after):
            return None
        return self._lines(self._original.correlate1d, input, (weights,), axis, output, after)

    def uniform_filter1d(self, input, size, axis, output, *after):
        if input.size < MIN_LINES and getattr(_waiting, "filter", None) is None:
            return self._original.uniform_filter1d(input, size, axis, output, *after)
        if len(after) == 3 and self._alone("uniform_filter1d", "uniform", size, input, axis, output, *after):
            return None
        return self._lines(self._original.uniform_filter1d, input, (size,), axis, output, after)

    def min_or_max_filter1d(self, input, size, axis, output, *after):
        if input.size < MIN_LINES and getattr(_waiting, "filter", None) is None:
            return self._original.min_or_max_filter1d(input, size, axis, output, *after)
        if len(after) == 4 and self._alone("min_or_max_filter1d", "minimum" if after[3] else "maximum", size, input, axis, output, *after):
            return None
        return self._lines(self._original.min_or_max_filter1d, input, (size,), axis, output, after)

    def spline_filter1d(self, input, order, axis, output, mode):
        if _own(input) and type(output) is np.ndarray and order in _POLES and trusted("spline_filter1d", self._spline_agrees, input.size, WORTH):
            if _core.image_spline1d(input, _POLES[order], axis, output, mode):
                return None
        return self._lines(self._original.spline_filter1d, input, (order,), axis, output, (mode,))

    def _spline_agrees(self):
        def run(x, own, order, axis, mode):
            out = np.empty(x.shape)
            if own:
                return out if _core.image_spline1d(x, _POLES[order], axis, out, mode) else None
            self._original.spline_filter1d(x, order, axis, out, mode)
            return out

        return _agrees(run, [(order, axis, mode) for mode in range(7) for axis, order in ((mode % 2, 3), (1 - mode % 2, 2 + mode % 4))])

    def _around(self, name, input, footprint, output, mode, call):
        """call(function, x, footprint, output, mode, origins), a filter with a
        footprint, with our own loop `name`. False if left undone."""
        mode = _one_mode(mode)
        if mode is None or not _own(input) or input.ndim < 2 or type(output) is not np.ndarray or type(footprint) is not np.ndarray:
            return False

        shape = np.random.default_rng(3).normal(size=(3, 4))
        shape = shape if footprint.dtype.kind == "f" else shape > -0.5

        def run(x, own, mode):
            out = np.empty_like(x)
            done = call(own, x, shape, out, mode, [0, 1])
            return out if done or not own else None

        return trusted(name, lambda: _agrees(run, ((2,), (4,)), order=name != "correlate"), input.size * footprint.size, 4 * WORTH)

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

        def call(own, x, footprint, out, mode, origins, rank=3, cval=0.5):
            if own:
                return _core.image_rank(x, rank, footprint, out, mode, cval, origins, True)
            return function(x, rank, footprint, out, mode, cval, origins)

        if self._around("rank_filter", input, footprint, output, mode, call):
            if call(True, input, footprint, output, _one_mode(mode), origins, rank, cval):
                return None
        run = lambda x, made, _: function(x, rank, footprint, made, mode, cval, origins)
        if not self._rows(run, input, footprint, output, mode, MIN_ITEMS):
            return function(input, rank, footprint, output, mode, cval, origins)

    def correlate(self, input, weights, output, mode, cval, origins):
        function = self._original.correlate

        def call(own, x, weights, out, mode, origins, cval=0.5):
            if own:
                return _core.image_correlate(x, weights, out, mode, cval, origins)
            return function(x, weights, out, mode, cval, origins)

        if self._around("correlate", input, weights, output, mode, call):
            if call(True, input, weights, output, _one_mode(mode), origins, cval):
                return None
        run = lambda x, made, _: function(x, weights, made, mode, cval, origins)
        if not self._rows(run, input, weights, output, mode):
            return function(input, weights, output, mode, cval, origins)

    def min_or_max_filter(self, input, footprint, structure, output, mode, cval, origins, minimum):
        function = self._original.min_or_max_filter

        def call(own, x, footprint, out, mode, origins, structure=None, cval=0.5, minimum=minimum):
            if own:
                return _core.image_extreme(x, footprint, structure, out, mode, cval, origins, bool(minimum))
            return function(x, footprint, structure, out, mode, cval, origins, minimum)

        if self._around(f"min_or_max_filter {minimum}", input, footprint, output, mode, call):
            if call(True, input, footprint, output, _one_mode(mode), origins, structure, cval):
                return None
        run = lambda x, made, _: function(x, footprint, structure, made, mode, cval, origins, minimum)
        if not self._rows(run, input, footprint, output, mode):
            return function(input, footprint, structure, output, mode, cval, origins, minimum)

    def binary_erosion(self, input, structure, mask, output, border, origins, invert, center, coordinates):
        """One pass. Passes that keep a list of changed places are scipy's."""
        function = self._original.binary_erosion
        if not coordinates and all(type(x) is np.ndarray and x.dtype == bool for x in (input, output)) and input.size >= MIN_OWN:
            changed = _core.image_erosion(input, structure, mask, output, int(border), list(origins), bool(invert))
            if changed is not None:
                return int(changed)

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
        if mapping is None and _own(input) and type(output) is np.ndarray and output.size >= MIN_OWN and order in (1, 3) and len(after) == 3:
            if trusted("geometric_transform", self._transform_agrees, output.size, WORTH):
                if coordinates is None or type(coordinates) is np.ndarray:
                    if _core.image_transform(input, matrix, shift, coordinates, output, order, mode, cval, after[0]):
                        return None
        if mapping is None and output.size * (order + 1) ** input.ndim >= MIN_POINTS and not np.may_share_memory(input, output):
            if coordinates is not None:
                axis = 0 if len(output) >= 2 * threads() else max(range(output.ndim), key=lambda i: output.shape[i])

                def job(lo, hi):
                    part = (*(slice(None),) * axis, slice(lo, hi))
                    function(input, None, coordinates[(slice(None), *part)], None, None, output[part], order, mode, cval, *after)

                ranges = [] if np.may_share_memory(coordinates, output) else split.bounds(output.shape[axis])
            else:

                # A place is shift + row * matrix[:, 0] + column * matrix[:, 1]
                # and so on, summed in this order, so the first two terms can
                # stand for a row. A row has to be worth a call.
                def job(lo, hi):
                    for row, start in zip(range(lo, hi), _starts(matrix, shift, range(lo, hi), once)):
                        function(input, None, None, matrix, start, output[row : row + 1], order, mode, cval, *after)

                once = self._rounds_once()
                fits = once is not None and matrix.shape == (input.ndim, output.ndim) and shift.shape == (input.ndim,)
                fits = fits and plain(input) and input.flags.aligned and output.size >= MIN_ROW * len(output)
                fits = fits and np.isfinite(matrix).all() and np.isfinite(shift).all()
                ranges = split.bounds(len(output)) if fits else []
            if split.pieces(job, ranges) is not None:
                return None
        return function(input, mapping, coordinates, matrix, shift, output, order, mode, cval, *after)

    def _rounds_once(self):
        """Whether scipy was compiled to round a * b + c once, in the places of
        a transform; None if neither way gives its bits."""
        turn, move = np.array([[0.8, 0.3], [-0.2, 0.9]]), np.array([3.1, 4.7])

        def agrees(once):
            x = np.random.default_rng(0).normal(size=(90, 80))
            whole, rows = np.empty((2, 70, 41))
            run = lambda start, out: self._original.geometric_transform(x, None, None, turn, start, out, 1, _CONSTANT, 0.5, 0, None, None)
            run(move, whole)
            for row, start in enumerate(_starts(turn, move, range(len(rows)), once)):
                run(start, rows[row : row + 1])
            return whole.tobytes() == rows.tobytes()

        return next((once for once in (False, True) if trusted(f"rows, once {once}", lambda: agrees(once))), None)

    def _transform_agrees(self):
        turn, move = np.array([[0.8, 0.3], [-0.2, 0.9]]), np.array([3.1, 4.7])
        spots = np.random.default_rng(1).uniform(-9, 40, (2, 9, 41))

        def run(x, own, order, mode, mapped, narrow):
            out = np.empty((9, 41), "f" if narrow else x.dtype)
            given = (None, None, spots) if mapped else (turn, move, None)
            if own:
                return out if _core.image_transform(x, *given, out, order, mode, 0.5, 0) else None
            self._original.geometric_transform(x, None, given[2], given[0], given[1], out, order, mode, 0.5, 0, None, None)
            return out

        return _agrees(run, itertools.product((1, 3), range(6), (False, True), (False, True)))

    def _zoom_agrees(self):
        zoom, shift = np.array([0.83, 1.21]), np.array([-2.3, 1.7])

        def run(x, own, order, mode, grid, narrow):
            out = np.empty((25, 41), "f" if narrow else x.dtype)
            if own:
                return out if _core.image_zoom(x, zoom, shift, out, order, mode, 0.5, 0, grid) else None
            self._original.zoom_shift(x, zoom, shift, out, order, mode, 0.5, 0, grid)
            return out

        return _agrees(run, itertools.product((1, 3), range(6), (False, True), (False, True)))

    def zoom_shift(self, input, zoom, shift, output, order, mode, cval, *after):
        """The shift is added to the row number first, so it can stand for the
        rows before a part, along an axis where that sum is exact."""
        function = self._original.zoom_shift
        if _own(input) and type(output) is np.ndarray and output.size >= MIN_OWN and order in (1, 3) and len(after) == 2:
            if trusted("zoom_shift", self._zoom_agrees, output.size, WORTH):
                if _core.image_zoom(input, zoom, shift, output, order, mode, cval, after[0], bool(after[1])):
                    return None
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


def _given(kind, given, mode, value, origin):
    """A filter along one axis as csrc/image.cpp reads it."""
    weights, size = (given, 0) if kind == "correlate" else (None, given)
    return kind, weights, size, mode, value, origin


class _Support(Module):
    """Filters write all of their output, so it need not be cleared first."""

    def _get_output(self, output, input, shape=None, complex_output=False):
        if input.size >= MIN_ITEMS and not complex_output and plain(input) and (output is None or output is np.float64 or output is np.float32):
            return np.empty(input.shape if shape is None else shape, dtype=input.dtype if output is None else output)
        return self._original._get_output(output, input, shape, complex_output)


def _starts(matrix, shift, rows, once):
    """shift + row * matrix[:, 0] for each row, rounded once or twice."""
    if not once:
        return [shift + row * matrix[:, 0] for row in rows]
    terms = [(Fraction(a), Fraction(b)) for a, b in zip(matrix[:, 0].tolist(), shift.tolist())]
    return [np.array([float(row * a + b) for a, b in terms]) for row in rows]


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
    for name in ("gaussian_filter", "maximum_filter", "minimum_filter", "sobel", "prewitt"):
        function = getattr(_filters, name)
        patch(_filters, name, image.in_one_go)
        for module in (scipy.ndimage, _morphology._filters):
            if getattr(module, name) is function:
                put(module, name, getattr(_filters, name))
    for module in (_filters, _interpolation):
        put(module, "_ni_support", _Support(module._ni_support))

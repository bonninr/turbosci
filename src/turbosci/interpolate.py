"""Interpolators evaluated at many points."""
from __future__ import annotations

import copy
import math
import platform

import numpy as np
import scipy.interpolate
import scipy.interpolate._bsplines as _bsplines
import scipy.linalg.cython_lapack as _lapack
import scipy.spatial
import scipy.spatial._qhull as _qhull
from scipy.interpolate import BSpline, interp1d
from scipy.optimize import minimize_scalar
from turbonum import split, threads

from . import _core, distance
from ._common import MIN_ITEMS, patch, plain, put, trusted

MIN_QUERIES = 1 << 12
MIN_LOOKUPS = 1 << 13
# The most axes of a grid in our own loop.
MOST_AXES = 6
# Points to be found in a triangulation, and its axes.
MIN_PLACES = 1 << 9
MOST_MESH_AXES = 8
MIN_SIMPLICES = 1 << 8
_EPS = float(np.finfo(np.float64).eps)


def _straight(self, x_new):
    """interp1d between points in order with our own loop, or None."""
    low, high = np.asarray(self._fill_value_below), np.asarray(self._fill_value_above)
    if x_new.dtype.itemsize > 8 or low.size != 1 or high.size != 1 or not low.dtype.kind in "biuf" or not high.dtype.kind in "biuf":
        return None
    at, value, x = (np.ascontiguousarray(x, dtype=np.float64) for x in (self.x, self.y, x_new))
    made = np.empty(x.shape)
    return made if _core.straight(at, value, x, bool(self.bounds_error), float(low.item()), float(high.item()), made) else None


def _lines_agree(original) -> bool:
    r = np.random.default_rng(0)
    for at in (np.sort(r.random(30)), np.r_[0.0, 0.0, 1e-9, 0.5, 0.5, 1.0]):
        line = interp1d(at, r.normal(size=at.size), bounds_error=False, fill_value=(-7.0, 7.0))
        x = np.r_[r.random(300) * 1.2 - 0.1, at, np.nan]
        if original(line, x).tobytes() != _straight(line, x).tobytes():
            return False
    return True


def _evaluate(original):
    """interp1d from here on in our own loop or in numpy.interp, which works
    without the interpreter lock; the splines keep it."""

    def wrapper(self, x_new):
        if plain(x_new) and x_new.ndim == 1 and x_new.size >= MIN_LOOKUPS:
            if getattr(self, "_call", None) is interp1d._call_linear_np and not self._extrapolate:
                if trusted("straight", lambda: _lines_agree(original)):
                    found = _straight(self, x_new)
                    if found is not None:
                        return found
                found = split.rows(lambda part: original(self, part), x_new) if x_new.size >= MIN_ITEMS else None
                if found is not None:
                    return found
        return original(self, x_new)

    return wrapper


def _on_grid(self, xi):
    """Linear interpolation of plain numbers with our own loop, or None."""
    values, fill = self._values, None if self.bounds_error else self.fill_value
    if type(values) is not np.ndarray or values.dtype != np.float64 or not (values.flags.c_contiguous and values.flags.aligned) or xi.dtype.itemsize > 8:
        return None
    if not values.ndim == len(self._grid) == xi.shape[1] <= MOST_AXES or min(values.shape) < 2:
        return None
    if not isinstance(fill, (int, float, np.floating, type(None))):
        return None
    grid = [np.ascontiguousarray(x, dtype=np.float64) for x in self._grid]
    xi, made = np.ascontiguousarray(xi, dtype=np.float64), np.empty(len(xi))
    # What is left has something for scipy to report.
    return made if _core.linear(values, grid, xi, bool(self.bounds_error), fill, made) else None


def _agree(original) -> bool:
    r = np.random.default_rng(0)
    grid = scipy.interpolate.RegularGridInterpolator([np.sort(r.random(n)) for n in (5, 9, 14)], r.normal(size=(5, 9, 14)), bounds_error=False, fill_value=None)
    xi = r.random((999, 3))
    return original(grid, xi).tobytes() == _on_grid(grid, xi).tobytes()


def _grid(original):
    """Linear interpolation from three dimensions on; others gain too little."""

    def wrapper(self, xi, method=None, *, nu=None):
        chosen = self.method if method is None else method
        if type(chosen) is str and chosen == "linear" and nu is None:
            if plain(xi) and xi.ndim == 2 and xi.shape[1] > 2 and len(xi) >= MIN_QUERIES:
                if trusted("linear", lambda: _agree(original)):
                    found = _on_grid(self, xi)
                    if found is not None:
                        return found
            if plain(xi) and xi.ndim == 2 and xi.shape[1] > 2 and len(xi) >= MIN_ITEMS:
                found = split.rows(lambda part: original(self, part, method), xi)
                if found is not None:
                    return found
        return original(self, xi, method, nu=nu)

    return wrapper


class _Tree:
    """The tree of a nearest neighbour interpolator, with our own grid."""

    def __init__(self, tree):
        self._tree = tree

    def __getattr__(self, name):
        return getattr(self._tree, name)

    def query(self, x, **options):
        if not options and distance.trusted("tree", lambda: distance._near_agrees(type(self._tree))):
            found = distance.nearest(self._tree, self._tree.query, x)
            if found is not None:
                return found
        try:
            return self._tree.query(x, **{"workers": threads(), **options})
        except RuntimeError:  # no more threads to be had
            return self._tree.query(x, **options)


def _nearest(original):
    def wrapper(self, *args, **query_options):
        if "workers" not in query_options and not split.in_worker() and type(getattr(self, "tree", None)) is scipy.spatial.cKDTree:
            if args and all(type(x) is np.ndarray for x in args) and args[0].size >= MIN_QUERIES * self.points.shape[1]:
                self = copy.copy(self)
                self.tree = _Tree(self.tree)
        return original(self, *args, **query_options)

    return wrapper


def _mesh(tri):
    return tri.equations, tri.transform, tri.neighbors, tri.min_bound, tri.max_bound, tri.paraboloid_scale, tri.paraboloid_shift


def _fits(tri, x) -> bool:
    return type(x) is np.ndarray and x.dtype.kind == "f" and x.dtype.itemsize <= 8 and x.ndim >= 2 and x.shape[-1] == tri.ndim <= MOST_MESH_AXES and x.size >= MIN_PLACES * x.shape[-1]


def _places(tri, x, tol):
    """Delaunay.find_simplex with our own walk, or None."""
    eps = 100 * _EPS if tol is None else float(tol)
    rows = np.ascontiguousarray(x.reshape(-1, x.shape[-1]), dtype=np.float64)
    made = np.empty(len(rows), np.intc)
    return made.reshape(x.shape[:-1]) if _core.find_simplices(*_mesh(tri), eps, math.sqrt(eps), rows, made) else None


def _try_mesh():
    """Points, and places in between, on edges and outside."""
    r = np.random.default_rng(0)
    for d in (2, 3):
        points = np.concatenate([r.random((60, d)), r.integers(0, 4, (30, d)) / 3])
        yield scipy.spatial.Delaunay(np.unique(points, axis=0)), np.concatenate([r.random((800, d)) * 1.2 - 0.1, points, (points[:-1] + points[1:]) / 2])


def _find_simplex(original):
    def agrees():
        return all(original(tri, x).tobytes() == _places(tri, x, None).tobytes() for tri, x in _try_mesh())

    def wrapper(self, xi, bruteforce=False, tol=None):
        if bruteforce is False and _fits(self, xi) and (tol is None or type(tol) is float and tol >= 0) and trusted("find_simplex", agrees):
            found = _places(self, xi, tol)
            if found is not None:
                return found
        return original(self, xi, bruteforce, tol)

    return wrapper


def _on_mesh(self, xi, tolerance):
    values = self.values
    if type(values) is not np.ndarray or values.dtype != np.float64 or values.ndim != 2 or not values.flags.c_contiguous or type(xi) is not np.ndarray or xi.dtype != np.float64 or not xi.flags.c_contiguous:
        return None
    made = np.empty((len(xi), values.shape[1]))
    done = _core.on_mesh(*_mesh(self.tri), 100 * _EPS * float(tolerance), math.sqrt(_EPS), xi, self.tri.simplices, values, float(self.fill_value), made)
    return made if done else None


def _linear_nd(original):
    def agrees():
        for tri, x in _try_mesh():
            for shape in ((), (3,)):
                line = scipy.interpolate.LinearNDInterpolator(tri, np.random.default_rng(1).normal(size=(len(tri.points), *shape)))
                if np.asarray(original(line, x)).tobytes() != _on_mesh(line, x, 1.0).tobytes():
                    return False
        return True

    def wrapper(self, xi, simplex_tolerance=1.0):
        if _fits(self.tri, xi) and trusted("on_mesh", agrees):
            found = _on_mesh(self, xi, simplex_tolerance)
            if found is not None:
                return found
        return original(self, xi, simplex_tolerance)

    return wrapper


# How BLAS rounds on this machine, by the number of axes.
_ways: dict = {}


def _transforms(original):
    """The barycentric transforms of all simplices, in two and three axes."""

    def own(points, simplices, eps, way):
        n, d = len(simplices), points.shape[1]
        made, left = np.empty((n, d + 1, d)), np.empty(n, bool)
        if not _core.mesh_transforms(points, simplices, way, made, left):
            return None
        if left.any():
            made[left] = original(points, simplices[left], eps)
        return made

    def find(d):
        r = np.random.default_rng(d)
        points = np.concatenate([r.normal(size=(600, d)), r.integers(0, 5, (100, d)) * 0.25])
        simplices = r.integers(0, len(points), (1500, d + 1)).astype(np.intc)
        expected = original(points, simplices, _EPS).tobytes()
        _ways[d] = next((way for way in range(16) if own(points, simplices, _EPS, way).tobytes() == expected), None)
        return _ways[d] is not None

    def wrapper(points, simplices, eps):
        d = points.shape[1]
        if d in (2, 3) and len(simplices) >= MIN_SIMPLICES and simplices.dtype == np.intc and trusted(f"transforms {d}", lambda: find(d)):
            found = own(points, simplices, eps, _ways[d])
            if found is not None:
                return found
        return original(points, simplices, eps)

    return wrapper


# scipy's names of the kernels that are functions of the distance, in the
# order of those in rbf.cpp.
_KERNELS = "linear", "thin_plate_spline", "cubic", "quintic", "multiquadric", "inverse_multiquadric", "inverse_quadratic", "gaussian"


def _nearby(self, x):
    """The function through the nearest points of each place, or None."""
    dims, sides, n = x.shape[1], self.d.shape[1], self.neighbors + len(self.powers)
    if len(x) * n > 1 << 25 or self.powers.max(initial=0) > 2:
        return None
    _, members = self._tree.query(x, self.neighbors)
    members, group = np.unique(np.sort(members.reshape(len(x), -1), axis=1), return_inverse=True, axis=0)
    group = group.reshape(-1)
    counts, order = np.bincount(group, minlength=len(members)), np.argsort(group, kind="stable")
    if counts.max() * n >= 1_000_000:  # scipy takes the places in parts
        return None
    start = np.concatenate([[0], np.cumsum(counts)])
    vectors, solved = np.empty((len(x), n)), np.empty((len(members), sides, n))
    if not _core.rbf_systems(x, self.y, self.d, self.smoothing, _KERNELS.index(self.kernel), float(self.epsilon), self.powers, members, start, order, _lapack.__pyx_capi__["dsysv"], vectors, solved):
        return None
    made = np.empty((len(x), sides))
    alone = counts == 1 if sides == 1 else np.zeros(len(counts), bool)
    if alone.any():
        at = start[:-1][alone]
        made[order[at]] = (vectors[at][:, None, :] @ solved[alone].reshape(-1, n, 1))[:, 0]
    for g in np.flatnonzero(~alone).tolist():
        lo, hi = start[g], start[g + 1]
        made[order[lo:hi]] = vectors[lo:hi] @ solved[g].T
    return made.view(self.d_dtype).reshape((len(x), *self.d_shape))


# Apple's BLAS solves nearly singular systems in another way at each place in
# memory: on Intel processors two calls of scipy may lie far apart.
UNSTEADY = (platform.system(), platform.machine()) == ("Darwin", "x86_64")


def _radial(original):
    def agrees(kernel):
        r = np.random.default_rng(0)
        for dims, sides in ((2, ()), (3, (2,))):
            points, places = r.random((70, dims)) * 5, r.random((40, dims)) * 5
            places = np.concatenate([places, places[:9] + 1e-9])
            line = scipy.interpolate.RBFInterpolator(points, r.normal(size=(70, *sides)), neighbors=17, kernel=kernel, epsilon=0.7, smoothing=0.01, degree=2)
            if original(line, places).tobytes() != _nearby(line, places).tobytes():
                return False
        return True

    def wrapper(self, x):
        if self.neighbors is not None and type(x) is np.ndarray and x.dtype == np.float64 and x.ndim == 2 and len(x) >= 16 and x.shape[1] == self.y.shape[1] <= 3 and type(self.y) is np.ndarray:
            if self.kernel in _KERNELS and not UNSTEADY and np.isfinite(x).all() and trusted(f"radial {self.kernel}", lambda: agrees(self.kernel)):
                found = _nearby(self, np.ascontiguousarray(x))
                if found is not None:
                    return found
        return original(self, x)

    return wrapper


class _Undone(Exception):
    """scipy is to do the work."""


def _smooth(x, y, w, lam):
    """The smoothing spline of a line of numbers, or None."""
    n = x.size
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    w = np.ones(n) if w is None else np.ascontiguousarray(w)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(w).all() and (x[1:] > x[:-1]).all() and (w > 0).all()):
        return None
    t = np.r_[[x[0]] * 3, x, [x[-1]] * 3]
    design = BSpline.design_matrix(x, t, 3)
    first = np.minimum(np.arange(n), n - 2)
    if design.indices.size != 4 * n or not (design.indices.reshape(n, 4) == first[:, None] + np.arange(4)).all():
        return None
    bands = _core.Smoothing(x, y, w, design.data, _lapack.__pyx_capi__["dgbsv"], _lapack.__pyx_capi__["dpbtrf"])

    def criterion(lam):
        found = bands.at(lam)
        if found is None:
            raise _Undone
        rest, trace = found
        return np.linalg.norm(rest) ** 2 / n / (1 - np.float64(trace) / n) ** 2

    if lam is None:
        try:
            best = minimize_scalar(criterion, bounds=(0, n), method="Bounded")
        except _Undone:
            return None
        if not best.success:
            return None
        lam = best.x
    c = bands.coefficients(lam)
    if c is None:
        return None
    c0, c1, cm0, cm1 = c[0:1], c[1:2], c[-1:-2:-1], c[-2:-3:-1]
    c = np.r_[c0 * (t[5] + t[4] - 2 * t[3]) + c1, c0 * (t[5] - t[3]) + c1, c[1:-1], cm0 * (t[-4] - t[-6]) + cm1, cm0 * (2 * t[-4] - t[-5] - t[-6]) + cm1]
    return BSpline.construct_fast(t, c, 3, axis=0)


def _smoothing_spline(original):
    def agrees():
        r = np.random.default_rng(0)
        x = np.sort(r.random(40)) * 7
        y = np.sin(x) + r.normal(0, 0.2, 40)
        for given in ((None, None), (r.random(40) + 0.5, None), (None, 0.7)):
            a, b = original(x, y, *given), _smooth(x, y, *given)
            if b is None or a.t.tobytes() != b.t.tobytes() or a.c.tobytes() != b.c.tobytes():
                return False
        return True

    def wrapper(x, y, w=None, lam=None, *, axis=0):
        lines = all(type(v) is np.ndarray and v.ndim == 1 and v.dtype == np.float64 for v in ((x, y) if w is None else (x, y, w)))
        if lines and x.size == y.size >= 16 and (w is None or w.size == x.size) and type(axis) is int and axis in (0, -1):
            if (lam is None or type(lam) in (float, int, np.float64) and lam >= 0) and trusted("smoothing", agrees):
                found = _smooth(x, y, w, lam)
                if found is not None:
                    return found
        return original(x, y, w, lam, axis=axis)

    return wrapper


def install():
    patch(_bsplines, "make_smoothing_spline", _smoothing_spline)
    put(scipy.interpolate, "make_smoothing_spline", _bsplines.make_smoothing_spline)
    patch(scipy.spatial.Delaunay, "find_simplex", _find_simplex)
    patch(scipy.interpolate.LinearNDInterpolator, "_evaluate_double", _linear_nd)
    patch(_qhull, "_get_barycentric_transforms", _transforms)
    patch(scipy.interpolate.RBFInterpolator, "__call__", _radial)
    patch(interp1d, "_evaluate", _evaluate)
    patch(scipy.interpolate.RegularGridInterpolator, "__call__", _grid)
    patch(scipy.interpolate.NearestNDInterpolator, "__call__", _nearest)

"""Every accelerated call against scipy itself, bit for bit."""
import gc
import itertools
import os
import pickle
import platform
import subprocess
import sys
import threading
import warnings
import weakref

import numpy as np
import pytest
import scipy
import scipy.cluster.hierarchy as hierarchy
import scipy.fft as fft
import scipy.integrate as integrate
import scipy.interpolate as interpolate
import scipy.ndimage as ndi
import scipy.optimize as optimize
import scipy.signal as signal
import scipy.spatial as spatial
import scipy.special as special
import scipy.stats as stats
from numpy._core import _multiarray_umath
from scipy.spatial import KDTree, distance

import turbosci
import turbosci.signal
from turbosci import _core

rng = np.random.default_rng(0)
X = rng.normal(size=(403, 601))
HOLES = X.copy()
HOLES[::37, ::41] = np.nan
CUBE = rng.integers(0, 255, (41, 53, 67)).astype(np.uint8)
A, B = rng.random((1201, 7)), rng.random((803, 7))
SOS = signal.butter(4, 0.1, output="sos")


# Smaller than in use, so that arrays of a test's size are split.
LEAST = {
    "image.MIN_READS": 1 << 16,
    "image.MIN_POINTS": 1 << 14,
    "image.MIN_LINES": 1 << 10,
    "distance.MIN_WORK": 1 << 18,
    "distance.MIN_QUERIES": 1 << 10,
    "spectra.MIN_SIZE": 1 << 10,
    "spectra.SLAB": 1 << 14,
    "signal.MIN_FFT": 1 << 16,
    "signal.MIN_OWN_FFT": 1,
    "segments.MIN_SEGMENTS": 1,
    "regions.MIN_POINTS": 1,
    "cluster.MIN_POINTS": 1,
    "signal.MIN_LINE": 1,
    "spectra.MIN_LINE": 1,
    "stats.MIN_PAIRS": 1 << 16,
    "stats.MIN_MOMENTS": 1,
    "stats.MIN_DRAWS": 1,
    "stats.MIN_TERMS": 1,
    "sparse.MIN_NUMBERS": 1,
    "interpolate.MIN_PLACES": 1,
    "interpolate.MIN_SIMPLICES": 1,
    "distance.MIN_PAIRS": 1,
    "distributions.MIN_PLACES": 1 << 8,
    "distributions.MIN_QUICK_PLACES": 1 << 8,
    "distributions.STEP": 1 << 5,
    "special.MIN_ROWS": 1,
    "signal.MIN_COSINES": 1 << 8,
    "signal.MIN_STRAIGHT": 1 << 8,
    "signal.MIN_WAVES": 1,
    "ode.MIN_SAMPLES": 1,
    "_common.PATIENT": False,
}


# Where the loops of our own are to run. Some need what the compiler for Windows
# lacks, and scipy does the work of those there.
OURS = platform.machine() in ("x86_64", "AMD64") and sys.platform != "win32"
# With AVX-512 numpy takes powers from another library, and BLAS has other loops:
# scipy does the work where their last bits are not those of ours.
_FEATURES = _multiarray_umath.__cpu_features__
AVX512 = any(_FEATURES.get(name) for name in ("AVX512_SKX", "X86_V4"))
OPEN = {"moments", "transforms 2", "transforms 3"} if AVX512 else set()
# Apple's BLAS rounds by the places of the numbers in memory: on Intel processors
# scipy's own results of these tests change from call to call.
VARYING = ("test_radial_functions", "test_pearson", "test_lines_of_numbers", "test_steps_of_solvers")
if (platform.system(), platform.machine()) == ("Darwin", "x86_64"):
    OPEN |= {"correlation", "cosine", "transforms 2", "transforms 3"}
    OPEN |= {f"radial {name}" for name in ("linear", "thin_plate_spline", "cubic", "quintic", "multiquadric", "inverse_multiquadric", "inverse_quadratic", "gaussian")}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name, value in LEAST.items():
        monkeypatch.setattr(f"turbosci.{name}", value)
    turbosci.uninstall()
    turbosci.set_threads(4)
    yield
    turbosci.uninstall()
    turbosci.set_threads(0)
    if OURS:  # else scipy does the work, and the tests show nothing
        known = turbosci._common._trusted
        # "... True" and "... False" are two ways of rounding: one of them has to agree.
        other = {name: name.replace(" True", " False") if " True" in name else name.replace(" False", " True") for name in known}
        assert not [name for name, same in known.items() if not same and not known.get(other[name]) and name not in OPEN]


def outcome(f):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            result = f()
        except Exception as error:
            return type(error).__name__, str(error)
    return result, sorted({str(w.message) for w in seen})


def layout(x):
    """The axes from the longest step in memory to the shortest: C or Fortran
    order and those between. scipy at times returns a view with gaps."""
    return sorted((i for i in range(x.ndim) if x.shape[i] > 1), key=lambda i: -abs(x.strides[i]))


ARM = platform.machine().lower() in ("arm64", "aarch64")
# clang picks which of two NaN a sum passes on, and with it the sign, in its own
# way: on Intel processors only macOS has a scipy from that compiler.
NAN_IS_OPEN = (platform.system(), platform.machine()) == ("Darwin", "x86_64")


def bits(x):
    if NAN_IS_OPEN and x.dtype.kind in "fc":
        x = np.atleast_1d(np.array(x, order="C"))
        reals = x.view(x.real.dtype)
        reals[np.isnan(reals)] = np.nan
    return x.tobytes()


def varies():
    test = os.environ.get("PYTEST_CURRENT_TEST", "")
    return NAN_IS_OPEN and any(f"::{name}[" in test for name in VARYING)


def check(f):
    turbosci.uninstall()
    expected = outcome(f)
    turbosci.install()
    found = outcome(f)
    assert expected[1] == found[1]
    assert type(expected[0]) is type(found[0])
    for x, y in zip(*(r if isinstance(r, tuple) else (r,) for r in (expected[0], found[0])), strict=True):
        if isinstance(x, np.ndarray) and x.dtype != object:
            assert x.dtype == y.dtype and x.shape == y.shape
            alike = np.allclose(x, y, 1e-6, 1e-9, equal_nan=True) if varies() else bits(x) == bits(y)  # compared here: pytest would take minutes to show how they differ
            assert alike, f"{np.sum((x != y) & ((x == x) | (y == y)))} of {x.size} values differ, or else the bits of zeros or NaN"
            assert layout(x) == layout(y)
        elif isinstance(x, (float, np.floating)) and varies():
            assert type(x) is type(y) and np.isclose(x, y, 1e-6, 1e-9, equal_nan=True)
        else:
            assert repr(x) == repr(y)


ONE = rng.random(100_003) * 6 - 2
ONE[::997] = np.resize([np.nan, np.inf, -np.inf, 0.0, -1.0], len(ONE[::997]))
TWO = np.roll(ONE, 5)


@pytest.mark.parametrize("dtype", ["f8", "f4"])
@pytest.mark.parametrize("name", sorted(turbosci.SPECIAL))
def test_special(name, dtype):
    f = getattr(special, name)
    n = 12_007 if name in ("gammaincinv", "betaincinv", "jv", "kv", "betainc") else len(ONE)
    args = [x[:n].astype(dtype) for x in (ONE, TWO, ONE[::-1])][: f.nin]
    check(lambda: f(*args))


OWN_SPECIAL = ("erf", "erfc", "ndtr", "expit", "gammaln", "psi", "j0", "ndtri")
PLACES = [0.0, -0.0, np.nan, -np.nan, np.inf, -np.inf, 1, 2, 3, 6, 8, 10, 13, 1000, 1e8, 1e17, 1e300, 5e-324, 1e-310, 1e-5, -1, -8, 709.5, 745.2]
PLACES += [np.nextafter(x, x + side) for x in (1, 2, 3, 5, 10, 13, 8 * 2**0.5, 1.4616321449683623, 0.1353352832366127, 0.8646647167633873) for side in (-1, 1)]


@pytest.mark.parametrize("name", OWN_SPECIAL)
def test_own_special(name):
    f = getattr(special, name)
    r = np.random.default_rng(30)
    n = 60_000
    for x in (
        r.normal(size=n),
        r.random(n) * 20,
        r.random(n) * 1500,
        np.exp(r.normal(size=n) * 12),
        np.exp(-r.random(n) * 700),
        -np.expm1(-r.random(n) * 36),
        np.floor(r.random(n) * 2000) / 32,
        np.tile(PLACES, 50),
        np.where(r.random(n) < 0.3, np.nan, r.random(n)),
        np.frombuffer(r.bytes(8 * n)),
    ):
        check(lambda: f(x))
        check(lambda: f(x[::-3]))
        check(lambda: f(x, out=x.copy()))
    check(lambda: [f(x) for x in PLACES + [0.3]])
    check(lambda: [f(np.linspace(0.1, 0.9, k)).tolist() for k in range(1, 40)])
    with np.errstate(all="raise"):
        check(lambda: f(np.tile(PLACES, 999)))


def test_own_special_is_used():
    turbosci.uninstall()
    ready = [turbosci._core.special_start(getattr(special, name)) for name in OWN_SPECIAL]
    for name in OWN_SPECIAL:
        turbosci._core.special_stop(getattr(special, name))
    # All or none: it is the processor and the C library that decide.
    assert len(set(ready)) == 1
    assert not turbosci._core.special_start(special.gammainc)
    with pytest.raises(TypeError):
        turbosci._core.special_start(len)


def _strict(action):
    with special.errstate(all=action):
        return special.gammaln(ONE)


@pytest.mark.parametrize("action", ["ignore", "warn", "raise"])
def test_special_errors(action):
    check(lambda: _strict(action))
    check(lambda: (_strict("ignore"), special.gammaln(ONE)))


def _in_place(x):
    x = x.copy()
    ndi.gaussian_filter(x, 2, output=x)
    return x


FILTERS = {
    "gaussian": lambda x, m: ndi.gaussian_filter(x, 2, mode=m),
    "gaussian_order": lambda x, m: ndi.gaussian_filter(x, 1.5, order=1, mode=m),
    "gaussian_in_place": lambda x, m: _in_place(x),
    "uniform": lambda x, m: ndi.uniform_filter(x, 5, mode=m),
    "uniform_origin": lambda x, m: ndi.uniform_filter(x, 4, origin=1, mode=m),
    "maximum": lambda x, m: ndi.maximum_filter(x, 5, mode=m),
    "minimum": lambda x, m: ndi.minimum_filter(x, (3, 1, 5)[: x.ndim], mode=m),
    "median": lambda x, m: ndi.median_filter(x, 3, mode=m, cval=0.5),
    "median_large": lambda x, m: ndi.median_filter(x, (9,) + (3,) * (x.ndim - 1), mode=m),
    "median_origin": lambda x, m: ndi.median_filter(x, 5, origin=-2, mode=m),
    "percentile": lambda x, m: ndi.percentile_filter(x, 30, size=4, mode=m),
    "sobel": lambda x, m: ndi.sobel(x, axis=0, mode=m),
    "laplace": lambda x, m: ndi.gaussian_laplace(x, 1, mode=m),
    "float_out": lambda x, m: ndi.uniform_filter(x, 3, output=np.float32, mode=m),
    "bad": lambda x, m: ndi.uniform_filter(x, 0, mode=m),
}


@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap"])
@pytest.mark.parametrize("data", ["matrix", "holes", "cube", "fortran", "thin"])
@pytest.mark.parametrize("name", FILTERS)
def test_filter(name, data, mode):
    x = {"matrix": X, "holes": HOLES, "cube": CUBE, "fortran": np.asfortranarray(X), "thin": X.reshape(-1)[:200_000].reshape(5, -1)}[data]
    if data == "holes" and name.startswith(("median", "percentile")):
        pytest.skip("scipy leaves the rank of NaN undefined")
    check(lambda: FILTERS[name](x, mode))


@pytest.mark.parametrize("metric", sorted(turbosci.METRICS) + ["seuclidean", "mahalanobis", "nope"])
def test_cdist(metric):
    check(lambda: distance.cdist(A, B, metric))
    check(lambda: distance.cdist(A > 0.5, B > 0.5, metric))
    check(lambda: distance.cdist(A.astype("f4"), B, metric.upper()))


SIGNALS = {
    "lfilter": lambda x, axis: signal.lfilter([1, 0.2], [1, -0.5, 0.2], x, axis=axis),
    "lfilter_fir": lambda x, axis: signal.lfilter([1, 0.2, 3], 2.0, x, axis),
    "lfilter_state": lambda x, axis: signal.lfilter([1.0, 0.2], [1, -0.5], x, axis=axis, zi=np.zeros([1 if i == axis % 2 else n for i, n in enumerate(x.shape)])),
    "filtfilt": lambda x, axis: signal.filtfilt([1, 0.2], [1, -0.5, 0.2], x, axis=axis),
    "filtfilt_pad": lambda x, axis: signal.filtfilt([1, 0.2], [1, -0.5], x, axis=axis, padlen=3),
    "sosfilt": lambda x, axis: signal.sosfilt(SOS, x, axis=axis),
    "sosfiltfilt": lambda x, axis: signal.sosfiltfilt(SOS, x, axis),
    "rank": lambda x, axis: stats.rankdata(x, axis=axis),
    "rank_dense": lambda x, axis: stats.rankdata(np.round(x, 1), "dense", axis=axis),
    "rank_omit": lambda x, axis: stats.rankdata(x, axis=axis, nan_policy="omit"),
    "rank_raise": lambda x, axis: stats.rankdata(x, axis=axis, nan_policy="raise"),
    "rank_flat": lambda x, axis: stats.rankdata(x),
}


@pytest.mark.parametrize("axis", [0, 1, -1, 5])
@pytest.mark.parametrize("data", ["matrix", "holes", "single", "ints"])
@pytest.mark.parametrize("name", SIGNALS)
def test_signal(name, data, axis):
    x = {"matrix": X, "holes": HOLES, "single": X.astype("f4"), "ints": (X * 10).astype(int)}[data]
    if name == "lfilter_state" and axis == 5:
        pytest.skip("not a state")
    check(lambda: SIGNALS[name](x, axis))


def _out(f, x, *args, **kwargs):
    """Into an array of the caller, with room around it."""
    room = np.full([n + 2 for n in np.shape(f(x, *args, **kwargs))], 7, dtype="f4")
    f(x, *args, output=room[(slice(1, -1),) * room.ndim], **kwargs)
    return room


def _same(f, x, *args, **kwargs):
    """The output is the input."""
    x = x.copy()
    f(x, *args, output=x, **kwargs)
    return x


def _cross(x):
    return ndi.generate_binary_structure(x.ndim, 1)


def _spots(x, shape=None):
    return np.random.default_rng(1).uniform(-9, 70, (x.ndim, *(shape or (150, 200))))


TURN = np.array([[0.9, 0.2, 0.013], [-0.21, 0.93, 0.1], [0.03, 0.1, 1.1]])
WARPS = {
    "spline": lambda x, m: ndi.spline_filter(x, 3, mode=m),
    "spline_5": lambda x, m: ndi.spline_filter(x, 5, np.float32, mode=m),
    "spline_1d": lambda x, m: ndi.spline_filter1d(x, 2, 0, mode=m),
    "spline_same": lambda x, m: _same(ndi.spline_filter, x.astype(float), mode=m),
    "map": lambda x, m: ndi.map_coordinates(x, _spots(x), mode=m, cval=3),
    "map_line": lambda x, m: ndi.map_coordinates(x, _spots(x, (30_000,)), order=1, mode=m),
    "map_ints": lambda x, m: ndi.map_coordinates(x, _spots(x).astype(int), order=2, mode=m),
    "map_raw": lambda x, m: ndi.map_coordinates(x, np.asfortranarray(_spots(x)), order=4, mode=m, prefilter=False),
    "map_out": lambda x, m: _out(ndi.map_coordinates, x, _spots(x), order=0, mode=m),
    "map_wide": lambda x, m: ndi.map_coordinates(x, _spots(x, (3, 9000)), order=1, mode=m),
    "affine": lambda x, m: ndi.affine_transform(x, TURN[: x.ndim, : x.ndim], 1.7, mode=m, cval=2),
    "affine_1": lambda x, m: ndi.affine_transform(x, TURN[: x.ndim, : x.ndim], [0.3, -7, 1][: x.ndim], order=1, mode=m),
    "affine_0": lambda x, m: _out(ndi.affine_transform, x, TURN[: x.ndim, : x.ndim], order=0, mode=m),
    "affine_plane": lambda x, m: ndi.affine_transform(x, TURN[: x.ndim, :2], 1, (170, 140), order=1, mode=m),
    "affine_line": lambda x, m: ndi.affine_transform(x, TURN[: x.ndim, :1] / 99, 1, (30_000,), order=1, mode=m),
    "affine_diagonal": lambda x, m: ndi.affine_transform(x, [0.7, 1.3, 1][: x.ndim], [0, 1.1, 0.3][: x.ndim], order=2, mode=m),
    "affine_homogeneous": lambda x, m: ndi.affine_transform(x, np.eye(x.ndim + 1) * 0.9 + np.eye(x.ndim + 1)[-1:].T * np.eye(x.ndim + 1)[-1:] * 0.1, mode=m),
    "affine_nan": lambda x, m: ndi.affine_transform(x, np.eye(x.ndim) * np.inf, order=1, mode=m),
    "affine_same": lambda x, m: _same(ndi.affine_transform, x, TURN[: x.ndim, : x.ndim], order=1, mode=m),
    "zoom": lambda x, m: ndi.zoom(x, 0.83, mode=m),
    "zoom_up": lambda x, m: ndi.zoom(x, (1.3, 1.1, 0.7)[: x.ndim], order=1, mode=m, cval=1),
    "zoom_grid": lambda x, m: ndi.zoom(x, 1.21, order=2, mode=m, grid_mode=True),
    "zoom_grid_0": lambda x, m: ndi.zoom(x, 1.21, order=0, mode=m, grid_mode=True),
    "zoom_raw": lambda x, m: ndi.zoom(x, 1, order=5, mode=m, prefilter=False),
    "zoom_out": lambda x, m: _out(ndi.zoom, x, 1.1, mode=m),
    "shift": lambda x, m: ndi.shift(x, 3, mode=m),
    "shift_part": lambda x, m: ndi.shift(x, (2.37, 0, 0.1)[: x.ndim], mode=m, cval=5),
    "shift_all": lambda x, m: ndi.shift(x, 2.37, order=1, mode=m),
    "shift_half": lambda x, m: ndi.shift(x, -20.5, order=0, mode=m),
    "rotate": lambda x, m: ndi.rotate(x[:, :400], 33, mode=m),
    "rotate_1": lambda x, m: ndi.rotate(x[:, :400], 200, axes=(0, x.ndim - 1), reshape=False, order=1, mode=m),
    "rotate_90": lambda x, m: ndi.rotate(x, 90, mode=m),
    "geometric": lambda x, m: ndi.geometric_transform(x[(slice(130),) * 2], lambda at: [a * 0.9 for a in at], order=1, mode=m),
    "bad_order": lambda x, m: ndi.zoom(x, 2, order=6, mode=m),
    "bad_matrix": lambda x, m: ndi.affine_transform(x, np.ones((x.ndim, 5)), mode=m),
    "bad_spots": lambda x, m: ndi.map_coordinates(x, np.ones((7, 200, 200)), mode=m),
    "complex": lambda x, m: ndi.rotate(np.nan_to_num(x[:, :400]) * (1 + 2j), 20, order=1, mode=m, cval=1j),
}
IMAGES = {
    "matrix": X[:, :307],
    "holes": HOLES[:, :307],
    "cube": CUBE,
    "single": X[:, :307].astype("f4"),
    "fortran": np.asfortranarray(X[:, :307]),
    "thin": X.reshape(-1)[:80_000].reshape(4, -1),
    "swapped": X[:200].astype(">f8"),
    "masked": np.ma.masked_greater(X[:200], 1),
}
MODES = ["reflect", "constant", "nearest", "mirror", "wrap", "grid-constant", "grid-wrap", "nope"]


def _with_modes(modes, *all_of):
    """Every mode for the images named, three of them for the others."""
    return [(d, m) for d in IMAGES for m in modes if d in all_of or m in ("constant", "mirror", "wrap")]


@pytest.mark.parametrize("data,mode", _with_modes(MODES, "matrix", "cube"))
@pytest.mark.parametrize("name", WARPS)
def test_warp(name, data, mode):
    check(lambda: WARPS[name](IMAGES[data], mode))


KERNEL = np.random.default_rng(2).normal(size=(5, 4, 3))
RAGGED = KERNEL > -0.5
SHAPES = {
    "correlate": lambda x, m: ndi.correlate(x, KERNEL[..., 0][(...,) + (None,) * (x.ndim - 2)], mode=m, cval=2),
    "convolve": lambda x, m: ndi.convolve(x, KERNEL[..., : x.ndim][: 3, :, 0] if x.ndim == 2 else KERNEL, mode=m, origin=1),
    "convolve_out": lambda x, m: _out(ndi.convolve, x, np.ones((3,) * x.ndim), mode=m),
    "convolve_same": lambda x, m: _same(ndi.convolve, x, np.ones((3,) * x.ndim), mode=m),
    "convolve_axes": lambda x, m: ndi.convolve(x, KERNEL[0], mode=m, axes=(0, 1)),
    "maximum": lambda x, m: ndi.maximum_filter(x, footprint=_cross(x), mode=m),
    "minimum_origin": lambda x, m: ndi.minimum_filter(x, footprint=RAGGED[..., 0][(...,) + (None,) * (x.ndim - 2)], origin=(-2, 1, 0)[: x.ndim], mode=m, cval=-1),
    "minimum_tall": lambda x, m: ndi.minimum_filter(x, footprint=np.eye(9)[(...,) + (None,) * (x.ndim - 2)], mode=m),
    "erosion": lambda x, m: ndi.grey_erosion(x, footprint=_cross(x), mode=m),
    "dilation": lambda x, m: ndi.grey_dilation(x, structure=KERNEL[:3, :3, 0][(...,) + (None,) * (x.ndim - 2)], mode=m),
    "closing": lambda x, m: ndi.grey_closing(x, size=3, mode=m),
    "gradient": lambda x, m: ndi.morphological_gradient(x, footprint=_cross(x), mode=m),
    "tophat": lambda x, m: ndi.white_tophat(x, structure=np.ones((3,) * x.ndim), mode=m),
    "complex": lambda x, m: ndi.convolve(x, KERNEL[..., 0][(...,) + (None,) * (x.ndim - 2)] * 1j, mode=m),
    "bad_origin": lambda x, m: ndi.convolve(x, np.ones((3,) * x.ndim), mode=m, origin=2),
    "bad_shape": lambda x, m: ndi.convolve(x, np.ones(3), mode=m),
}


@pytest.mark.parametrize("data,mode", _with_modes([*MODES[:5], "nope"], "matrix", "cube"))
@pytest.mark.parametrize("name", SHAPES)
def test_shape(name, data, mode):
    check(lambda: SHAPES[name](IMAGES[data], mode))


BINARY = {
    "erosion": lambda x, b: ndi.binary_erosion(x, border_value=b),
    "erosion_origin": lambda x, b: ndi.binary_erosion(x, RAGGED[..., 0][(...,) + (None,) * (x.ndim - 2)], border_value=b, origin=(1, -2, 0)[: x.ndim]),
    "erosion_mask": lambda x, b: ndi.binary_erosion(x, np.ones((3,) * x.ndim), mask=x > 0.4, border_value=b),
    "erosion_out": lambda x, b: _out(ndi.binary_erosion, x, border_value=b),
    "erosion_same": lambda x, b: _same(ndi.binary_erosion, x, border_value=b),
    "dilation": lambda x, b: ndi.binary_dilation(x, border_value=b),
    "dilation_even": lambda x, b: ndi.binary_dilation(x, np.ones((4,) * x.ndim), border_value=b),
    "three": lambda x, b: ndi.binary_dilation(x, iterations=3, border_value=b),
    "three_brute": lambda x, b: ndi.binary_dilation(x, iterations=3, border_value=b, brute_force=True),
    "until": lambda x, b: ndi.binary_erosion(x, iterations=0, border_value=b, brute_force=True),
    "until_mask": lambda x, b: ndi.binary_dilation(x > 2, iterations=-1, mask=x < 2.5, border_value=b, brute_force=True),
    "opening": lambda x, b: ndi.binary_opening(x, border_value=b),
    "closing": lambda x, b: ndi.binary_closing(x, np.ones((3,) * x.ndim), border_value=b),
    "hit": lambda x, b: ndi.binary_hit_or_miss(x),
    "fill": lambda x, b: ndi.binary_fill_holes(x),
    "distance": lambda x, b: ndi.distance_transform_edt(x),
    "bad_mask": lambda x, b: ndi.binary_erosion(x, mask=np.ones(3), border_value=b),
    "empty": lambda x, b: ndi.binary_erosion(x, np.zeros((3,) * x.ndim), border_value=b),
}


@pytest.mark.parametrize("border", [0, 1])
@pytest.mark.parametrize("data", [*IMAGES, "bool", "full"])
@pytest.mark.parametrize("name", BINARY)
def test_binary(name, data, border):
    x = {"bool": X > -0.8, "full": np.ones((300, 301), bool)}.get(data)
    x = np.maximum(np.nan_to_num(IMAGES[data]), 0) if x is None else x
    check(lambda: BINARY[name](x, border))


P = rng.random((1301, 7))
P[5] = P[9] = 0


@pytest.mark.parametrize("metric", sorted(turbosci.METRICS) + ["seuclidean", "mahalanobis", "nope", 5])
def test_pdist(metric):
    holes = P.copy()
    holes[::50, 1] = np.nan
    for x in (P, P > 0.5, P.astype("f4"), (P * 5).astype(int), np.asfortranarray(P), P[::-1, ::2], holes, P[:1250], P[:, :1]):
        check(lambda: distance.pdist(x, metric))
    check(lambda: distance.pdist(P, metric, out=np.zeros(1301 * 650)))
    check(lambda: distance.pdist(P, metric, out=np.zeros(5)))
    check(lambda: distance.pdist(P[:100], metric, w=np.arange(7)))
    check(lambda: distance.pdist(P[:, 0], metric))


def test_pdist_arguments():
    for p in (1, 1.5, 3, np.inf, 0.5, -1):
        check(lambda: distance.pdist(P, "minkowski", p=p))
    check(lambda: distance.pdist(P, "euclidean", p=3))
    check(lambda: distance.pdist(P.tolist()))
    check(lambda: distance.pdist(np.ma.masked_greater(P, 0.9)))


TREES = {
    "query": lambda t, x: t.query(x),
    "query_k": lambda t, x: t.query(x, 5),
    "query_list": lambda t, x: t.query(x, k=[2, 4], p=1),
    "query_bound": lambda t, x: t.query(x, 3, 0.1, 2, distance_upper_bound=0.05),
    "query_workers": lambda t, x: t.query(x, workers=2),
    "query_none": lambda t, x: t.query(x, workers=0),
    "query_bad": lambda t, x: t.query(x, k=0),
    "query_row": lambda t, x: t.query(x[0]),
    "query_shape": lambda t, x: t.query(x[:, :2]),
    "query_folded": lambda t, x: t.query(x[:2000].reshape(40, 50, -1), 2),
    "ball": lambda t, x: t.query_ball_point(x, 0.1),
    "ball_all": lambda t, x: t.query_ball_point(x, np.linspace(0, 0.2, len(x)), 1, 0.1, return_sorted=False),
    "ball_length": lambda t, x: t.query_ball_point(x, 0.1, return_length=True),
}


@pytest.mark.parametrize("data", ["plain", "ties", "holes", "single"])
@pytest.mark.parametrize("name", TREES)
def test_tree(name, data):
    r = np.random.default_rng(3)
    tree, x = KDTree(r.random((3000, 3))), r.random((5000, 3))
    if data == "ties":
        tree, x = KDTree(r.integers(0, 9, (3000, 3)) / 9), r.integers(0, 9, (5000, 3)) / 9
    elif data == "holes":
        x[70, 1] = np.nan
    elif data == "single":
        x = np.asfortranarray(x.astype("f4"))
    check(lambda: TREES[name](tree, x))
    plain = spatial.cKDTree(tree.data)
    check(lambda: TREES[name](plain, x))


CLOUDS = {
    "even": lambda r, n, d: r.random((n, d)),
    "lattice": lambda r, n, d: r.integers(0, 12, (n, d)) / 8,
    "pairs": lambda r, n, d: np.repeat(r.random(((n + 1) // 2, d)), 2, axis=0),
    "clusters": lambda r, n, d: r.normal(size=(n, d)) * 1e-3 + r.integers(0, 3, (n, 1)),
    "one_far": lambda r, n, d: np.r_[r.random((n - 1, d)), np.full((1, d), 1e6)],
    "flat": lambda r, n, d: r.random((n, d)) * ([1.0] * (d - 1) + [0.0]),
    "thin": lambda r, n, d: r.random((n, d)) * ([1.0] * (d - 1) + [1e-9]),
    "shifted": lambda r, n, d: r.random((n, d)) + 1e9,
    "tiny": lambda r, n, d: r.random((n, d)) * 1e-170,
    "huge": lambda r, n, d: r.random((n, d)) * 1e170,
}


@pytest.mark.parametrize("d", [1, 2, 3, 4])
@pytest.mark.parametrize("cloud", CLOUDS)
@np.errstate(all="ignore")
def test_grid_of_cells(cloud, d):
    r = np.random.default_rng(28)
    for n in (3, 300) if cloud in ("tiny", "flat") else (3, 400, 5000):
        points = CLOUDS[cloud](r, n, d)
        tree = KDTree(points)
        low, extent = points.min(axis=0), np.ptp(points[: n - 1], axis=0)
        x = low + extent * (r.random((1200, d)) * 1.2 - 0.1)
        x[:300] = points[r.integers(0, len(points), 300)]
        x[300] += 50 * extent
        reach = float(extent.max()) * (5 / n) ** (1 / d) / 2
        for k in (1, 2, 8, 33):
            check(lambda: tree.query(x, k))
        check(lambda: tree.query(x.reshape(12, 100, d), 3))
        check(lambda: tree.query(x, 2, 0, 2.0, np.inf, 1))
        for radius in (reach, 0, reach * r.random(1200), np.full(1200, reach)[:, None], -reach, np.nan, np.inf if n == 3 else reach / 5):
            check(lambda: tree.query_ball_point(x, radius).tolist())
            check(lambda: tree.query_ball_point(x, radius, return_length=True))
        check(lambda: tree.query_ball_point(x.reshape(12, 100, d), reach).tolist())
        check(lambda: tree.query_ball_point(x, reach, return_sorted=True).tolist())
        check(lambda: tree.query_ball_point(x, reach, 3).tolist())
        plain = spatial.cKDTree(points)
        for k in (1, 8, [2, 3]):
            check(lambda: plain.query(x, k))
        check(lambda: plain.query_ball_point(x, reach).tolist())
        check(lambda: plain.query_ball_point(x, reach, return_length=True))
        if cloud == "even":
            around = KDTree(points, boxsize=1.0)
            check(lambda: around.query(x % 1.0, 2))
            check(lambda: around.query_ball_point(x % 1.0, reach).tolist())
            if 1 < d < n:
                check(lambda: interpolate.NearestNDInterpolator(points, np.arange(n))(x))


@pytest.mark.skipif(ARM, reason="scipy may round once where the grid rounds twice")
def test_grid_of_cells_is_used(monkeypatch):
    turbosci.install()
    r = np.random.default_rng(29)
    done = []
    for name in ("near_nearest", "near_within"):
        original = getattr(turbosci._core, name)
        monkeypatch.setattr(turbosci._core, name, lambda *args, original=original: done.append(original(*args)) or done[-1])
    for d, make in itertools.product((2, 3), (KDTree, spatial.cKDTree)):
        tree, x = make(r.random((9000, d))), r.random((9000, d))
        done.clear()
        tree.query(x, 4)
        tree.query_ball_point(x, 0.05)
        interpolate.NearestNDInterpolator(x, x[:, 0])(x[::-1])
        # The first calls also compare the grid with a tree.
        assert len(done) >= 3 and all(left is not None and left.size < 9 for left in done)


MORE = {
    "savgol": lambda x, axis: signal.savgol_filter(x, 11, 3, axis=axis),
    "savgol_wrap": lambda x, axis: signal.savgol_filter(x, 7, 2, deriv=1, axis=axis, mode="wrap"),
    "resample": lambda x, axis: signal.resample_poly(x, 3, 2, axis=axis),
    "resample_line": lambda x, axis: signal.resample_poly(x, 2, 5, axis=axis, padtype="line"),
    "resample_mean": lambda x, axis: signal.resample_poly(x, 1, 4, axis=axis, padtype="mean"),
    "upfirdn": lambda x, axis: signal.upfirdn([1, 2, 3.5], x, 2, 3, axis=axis),
    "upfirdn_mode": lambda x, axis: signal.upfirdn(np.arange(9) * 1j, x, 1, 2, axis=axis, mode="reflect"),
    "decimate": lambda x, axis: signal.decimate(x, 4, axis=axis),
    "medfilt2d": lambda x, axis: signal.medfilt2d(x, 5),
    "medfilt2d_wide": lambda x, axis: signal.medfilt2d(x, (1, 9)[:: 1 if axis else -1]),
    "medfilt2d_even": lambda x, axis: signal.medfilt2d(x, 4),
    "medfilt": lambda x, axis: signal.medfilt(x, 3),
    "fftconvolve": lambda x, axis: signal.fftconvolve(x, x[:50, :60], "same"),
    "fftconvolve_axes": lambda x, axis: signal.fftconvolve(x, x[::-1], axes=axis),
    "oaconvolve": lambda x, axis: signal.oaconvolve(x, x[:20, :21]),
    "welch": lambda x, axis: signal.welch(x, nperseg=128, axis=axis),
    "welch_line": lambda x, axis: signal.welch(x.ravel()),
    "spectrogram": lambda x, axis: signal.spectrogram(x, nperseg=64, axis=axis),
    "stft": lambda x, axis: signal.stft(x, nperseg=100, axis=axis),
    "hilbert": lambda x, axis: signal.hilbert(x, axis=axis),
    "mannwhitneyu": lambda x, axis: tuple(stats.mannwhitneyu(x, x[::-1, ::-1] + 0.1, axis=axis)),
    "wilcoxon": lambda x, axis: tuple(stats.wilcoxon(x, axis=axis)),
    "kruskal": lambda x, axis: tuple(stats.kruskal(x, x[::-1, ::-1] + 0.1, axis=axis)),
    "friedman": lambda x, axis: tuple(stats.friedmanchisquare(x, x[::-1] * 1.1, x[:, ::-1] + 0.1, axis=axis)),
    "kendall": lambda x, axis: tuple(stats.kendalltau(x[0], x[1])),
    "spearman": lambda x, axis: tuple(stats.spearmanr(x[:, :40], axis=0)),
}


@pytest.mark.parametrize("axis", [0, 1, 5])
@pytest.mark.parametrize("data", ["matrix", "holes", "single", "ints", "bytes", "fortran", "list"])
@pytest.mark.parametrize("name", MORE)
def test_more(name, data, axis):
    x = {
        "matrix": X, "holes": HOLES, "single": X.astype("f4"), "ints": (X * 10).astype(int), "fortran": np.asfortranarray(X),
        "bytes": (np.clip(X * 40 + 128, 0, 255)).astype("u1"), "list": X,
    }[data]  # fmt: skip
    if data == "holes" and name in ("medfilt", "medfilt2d", "medfilt2d_wide"):
        pytest.skip("scipy leaves the rank of NaN undefined")
    if data == "list" and name in ("savgol", "medfilt2d", "wilcoxon"):
        x = X.tolist()
    check(lambda: MORE[name](x, axis))


def _overwritten(f, x):
    return f(x, axis=0, overwrite_x=True), x


FFTS = "fft ifft rfft irfft hfft ihfft fftn ifftn rfftn irfftn dct idst dctn".split()
LENGTHS = [(603, 601), (69, 4096), (3, 100_000), (30_000, 9), (43, 64, 101), (262_144,), (100_003,)]


@pytest.mark.parametrize("shape,dtype", [(s, t) for s in LENGTHS for t in "f8 f4 c16 c8".split()] + [(LENGTHS[0], t) for t in "i4 >f8 f2".split()])
def test_fft(shape, dtype):
    r = np.random.default_rng(4)
    x = (r.normal(size=shape) * 100 + (1j * r.normal(size=shape) if "c" in dtype else 0)).astype(dtype)
    for name in FFTS:
        f = getattr(fft, name)
        if name.endswith("n"):
            check(lambda: f(x))
            check(lambda: f(x, axes=[0], norm="ortho"))
            check(lambda: f(x, 500, axes=-1))
        else:
            check(lambda: f(x, axis=0))
            check(lambda: f(x, n=64, axis=-1, norm="forward"))
    for kind in (1, 3, 4):
        check(lambda: (fft.dct(x, kind), fft.idst(x, kind, axis=0)))
    turned = np.asfortranarray(x)
    check(lambda: (fft.fft(turned), fft.rfft(turned.real, axis=0), fft.fft(turned[:, 1:], axis=0) if x.ndim > 1 else None))
    check(lambda: fft.fft(x, axis=7))
    check(lambda: fft.fft(x, workers=3))
    check(lambda: fft.fft(x, workers=0))
    if x.ndim > 1:
        check(lambda: fft.fft2(x + 0j, overwrite_x=True))
        check(lambda: (fft.fft2(x + 0j, axes=(1, 0)), fft.fft2(turned + 0j), fft.ifft2(turned + 0j, norm="forward")))
        check(lambda: fft.rfft2(turned.real, axes=(1, 0)))
        check(lambda: _overwritten(fft.ifft, x + 0j))


def _smooth(least, most, factors):
    def rest(n):
        for p in factors:
            while n % p == 0:
                n //= p
        return n

    return [n for n in range(least, most) if rest(n) == 1]


TRANSFORMS = _smooth(2, 130, (2, 3, 5, 7, 11)) + [13, 26, 243, 300, 343, 700, 1000, 1008, 1024, 1100, 1210, 2002, 2048, 3125, 4096, 5005, 9900, 10_000, 10_240, 10_290, 11_000, 14_641, 16_384, 19_683, 20_480, 22_000]


@pytest.mark.parametrize("n", TRANSFORMS)
def test_transforms_of_a_length(n):
    r = np.random.default_rng(61)
    for lines in (1, 2, 5) if n < 5000 else (2,):
        z = r.normal(size=(lines, n)) + 1j * r.normal(size=(lines, n))
        for x in (z, z.T, z[0]):
            axis = int(x.shape[0] != n) if x.ndim > 1 else 0
            check(lambda: (fft.fft(x, axis=axis), fft.ifft(x, axis=axis), fft.fft(x.real, axis=axis), fft.ifft(x.real.copy(), axis=axis, norm="ortho")))
            check(lambda: (fft.rfft(x.real, axis=axis), fft.ihfft(x.imag.copy(), axis=axis)))
            check(lambda: (fft.irfft(x, n, axis=axis), fft.hfft(x, n, axis=axis, norm="ortho"), fft.irfft(x, n + 1, axis=axis)))


@pytest.mark.parametrize("n", [100_000, 131_072, 131_250, 161_051, 240_000, 2**17 * 3])
def test_long_transforms(n):
    r = np.random.default_rng(62)
    x = r.normal(size=(2, n))
    z = x + 1j * r.normal(size=(2, n))
    for lines in (slice(None), 0):
        check(lambda: (fft.fft(z[lines]), fft.ifft(z[lines])))
        check(lambda: (fft.fft(x[lines]), fft.rfft(x[lines]), fft.irfft(z[lines], n)))
        check(lambda: signal.hilbert(x[lines]))
    check(lambda: (fft.fft(z[:, ::2]), fft.rfft(x[0, ::-1]), fft.fft(z.T.copy(), axis=0)))
    check(lambda: _overwritten(lambda y, axis, overwrite_x: fft.fft(y, overwrite_x=overwrite_x), z.copy()))


@pytest.mark.parametrize("kind", ["zeros", "infinite", "nan", "huge", "sparse", "even"])
def test_transforms_of_odd_numbers(kind):
    r = np.random.default_rng(63)
    for shape in ((7, 60), (3, 24_000), (131_072,), (12, 10, 14)):
        x = r.normal(size=shape)
        if kind == "zeros":
            x = np.where(x > 0, 0.0, -0.0)
        elif kind == "infinite":
            x.flat[5] = np.inf
        elif kind == "nan":
            x.flat[-3] = np.nan
        elif kind == "huge":
            x *= 1e307
        elif kind == "sparse":
            x[..., 1:] = 0
        else:
            x[:] = -1.5
        z = np.empty(shape, complex)
        z.real, z.imag = x, x[..., ::-1]
        for f in (fft.fft, fft.ifft, fft.irfft, fft.fftn, fft.irfftn):
            check(lambda: (f(z), f(z.copy(), overwrite_x=True)))
        check(lambda: (fft.fft(x), fft.rfft(x), fft.rfftn(x), fft.fft2(x) if x.ndim > 1 else None))


@pytest.mark.parametrize("shape", [(6, 7), (7, 6), (8, 9), (64, 50), (45, 81), (1, 12), (12, 1), (2, 2), (12, 10, 14), (5, 6, 7, 8), (210, 330)])
def test_transforms_over_axes(shape):
    r = np.random.default_rng(64)
    x = r.normal(size=shape)
    z = x + 1j * r.normal(size=shape)
    d = len(shape)
    for axes in itertools.chain.from_iterable(itertools.permutations(range(d), k) for k in (1, 2, 3) if k <= d):
        for y in (z, np.asfortranarray(z)):
            check(lambda: (fft.fftn(y, axes=axes), fft.ifftn(y, axes=axes), fft.irfftn(y, axes=axes) if shape[axes[-1]] > 1 else None, fft.hfftn(y, axes=axes, norm="ortho") if shape[axes[-1]] > 1 else None))
            check(lambda: (fft.fftn(y.real, axes=axes), fft.ifftn(y.real.copy(order="K"), axes=axes), fft.rfftn(y.real, axes=axes)))
            check(lambda: fft.fftn(y.copy(order="K"), axes=axes, overwrite_x=True))
    check(lambda: (fft.fftn(z, axes=(0, 0)), fft.fftn(z[..., ::-1]), fft.fftn(np.broadcast_to(z, (3, *shape)))))


SPECTRA = {
    "welch": lambda x, axis: signal.welch(x, 100.0, nperseg=64, axis=axis),
    "welch_default": lambda x, axis: signal.welch(x, axis=axis),
    "welch_longer": lambda x, axis: signal.welch(x, 3, "boxcar", nperseg=50, noverlap=31, nfft=81, detrend=False, axis=axis),
    "welch_median": lambda x, axis: signal.welch(x, nperseg=48, average="median", scaling="spectrum", axis=axis),
    "welch_linear": lambda x, axis: signal.welch(x, nperseg=64, detrend="linear", axis=axis),
    "welch_sides": lambda x, axis: signal.welch(x, nperseg=64, return_onesided=False, axis=axis),
    "welch_odd": lambda x, axis: signal.welch(x, nperseg=45, noverlap=0, axis=axis),
    "welch_prime": lambda x, axis: signal.welch(x, nperseg=61, axis=axis),
    "welch_long": lambda x, axis: signal.welch(x, nperseg=100_000, axis=axis),
    "welch_window": lambda x, axis: signal.welch(x, window=np.hamming(40), axis=axis),
    "csd": lambda x, axis: signal.csd(x, x[::-1] if axis else x + 1, nperseg=64, axis=axis),
    "csd_same": lambda x, axis: signal.csd(x, x, nperseg=64, axis=axis),
    "coherence": lambda x, axis: signal.coherence(x, np.cumsum(x, axis=axis), nperseg=30, axis=axis),
    "periodogram": lambda x, axis: signal.periodogram(x, 10, axis=axis),
    "periodogram_window": lambda x, axis: signal.periodogram(x, 10, "hann", nfft=2048, axis=axis),
    "spectrogram": lambda x, axis: signal.spectrogram(x, 100, nperseg=64, axis=axis),
    "spectrogram_default": lambda x, axis: signal.spectrogram(x, axis=axis),
    "spectrogram_spectrum": lambda x, axis: signal.spectrogram(x, 7, ("gaussian", 9), 60, 20, 90, False, scaling="spectrum", axis=axis),
    "spectrogram_magnitude": lambda x, axis: signal.spectrogram(x, nperseg=33, mode="magnitude", axis=axis),
    "spectrogram_phase": lambda x, axis: signal.spectrogram(x, nperseg=32, mode="phase", axis=axis),
    "spectrogram_complex": lambda x, axis: signal.spectrogram(x, nperseg=32, mode="complex", return_onesided=False, axis=axis),
    "stft": lambda x, axis: signal.stft(x, 16, nperseg=64, axis=axis),
    "stft_odd": lambda x, axis: signal.stft(x, 16, nperseg=45, noverlap=40, nfft=50, axis=axis),
    "stft_even": lambda x, axis: signal.stft(x, 16, nperseg=64, boundary="even", axis=axis),
    "stft_bare": lambda x, axis: signal.stft(x, 16, nperseg=64, boundary=None, padded=False, detrend="constant", axis=axis),
    "stft_psd": lambda x, axis: signal.stft(x, 16, nperseg=64, scaling="psd", axis=axis),
    "istft": lambda x, axis: signal.istft(signal.stft(x, 16, nperseg=64, axis=-1)[2], 16, nperseg=64),
    "slices": lambda x, axis: signal.ShortTimeFFT(np.hanning(33), 10, 50, phase_shift=None).stft(x, axis=axis),
    "slices_phase": lambda x, axis: signal.ShortTimeFFT(np.hanning(33), 10, 50, mfft=40).stft(x, axis=axis),
    "slices_edge": lambda x, axis: signal.ShortTimeFFT(np.hanning(32), 7, 50, phase_shift=None).stft_detrend(x, "constant", padding="edge", axis=axis),
    "slices_squares": lambda x, axis: signal.ShortTimeFFT(np.hanning(32), 7, 50, phase_shift=None, scale_to="psd").spectrogram(x, detr="constant", p0=2, p1=9, axis=axis),
    "slices_detrend": lambda x, axis: signal.ShortTimeFFT(np.hanning(32), 7, 50, phase_shift=None).spectrogram(x, detr=np.cumsum, axis=axis),
    "slices_wrong": lambda x, axis: signal.ShortTimeFFT(np.hanning(32), 7, 50, phase_shift=None).stft(x, p0=-90, axis=axis),
}


@pytest.mark.parametrize("data", ["line", "rows", "columns", "fortran", "cube", "gaps", "single", "ints", "complex", "nan", "huge", "constant", "short"])
@pytest.mark.parametrize("name", SPECTRA)
def test_spectra(name, data):
    r = np.random.default_rng(65)
    x = {
        "line": lambda: r.normal(size=9000) + 3,
        "rows": lambda: r.normal(size=(3, 5000)),
        "columns": lambda: r.normal(size=(3000, 5)),
        "fortran": lambda: np.asfortranarray(r.normal(size=(130, 700))),
        "cube": lambda: r.normal(size=(130, 4, 300)),
        "gaps": lambda: r.normal(size=(280, 3000))[::2, ::-3],
        "single": lambda: r.normal(size=(140, 2000)).astype("f4"),
        "ints": lambda: r.integers(-99, 99, (2, 4000)),
        "complex": lambda: r.normal(size=(140, 900)) + 1j,
        "nan": lambda: np.where(r.random((130, 1500)) < 1e-4, np.nan, 1.0),
        "huge": lambda: r.normal(size=4000) * 1e200,
        "constant": lambda: np.full((130, 1000), 0.7),
        "short": lambda: r.normal(size=(130, 131)),
    }[data]()
    for axis in range(-1, x.ndim - 1) if x.ndim > 1 else (0, -1):
        check(lambda: SPECTRA[name](x, axis))
    check(lambda: SPECTRA[name](x.reshape(-1)[:3000], 0))


def _blobs(r, shape, share):
    x = ndi.gaussian_filter(r.normal(size=shape), 1.5)
    return x < np.quantile(x, share)


PLANES = [(1,), (70,), (5000,), (1, 1), (1, 90), (90, 1), (63, 64), (300, 257), (3, 4000), (2000, 3), (9, 20, 70), (40, 30, 64), (3, 5, 7, 66)]


@pytest.mark.parametrize("shape", PLANES)
def test_regions(shape):
    r = np.random.default_rng(70)
    d = len(shape)
    for share in (0.0, 0.02, 0.4, 0.6, 0.97, 1.0):
        for x in (_blobs(r, shape, share), r.random(shape) < share):
            forms = [ndi.generate_binary_structure(d, k) for k in range(1, d + 1)]
            odd = r.random((3,) * d) < 0.5
            for structure in (None, *forms, odd | odd[(slice(None, None, -1),) * d], odd, np.zeros((3,) * d), np.ones((3,) * (d + 1)), [1, 1, 1], np.ones((5,) * d)):
                check(lambda: ndi.label(x, structure))
                check(lambda: ndi.binary_fill_holes(x, structure))
                for iterations in (0, 2, 3, 14):
                    check(lambda: (ndi.binary_opening(x, structure, iterations), ndi.binary_dilation(x, structure, iterations, border_value=1)))
            among = r.random(shape) < 0.7
            check(lambda: ndi.binary_propagation(x & among, mask=among))
            check(lambda: ndi.binary_propagation(x, forms[-1], among))
            check(lambda: ndi.binary_erosion(x, None, -1, among, border_value=1))
            check(lambda: (ndi.binary_erosion(x, None, 3, among), ndi.binary_erosion(x, None, 3, among.astype(int)), ndi.binary_dilation(x, None, 2, among[..., :1])))
            check(lambda: (ndi.binary_erosion(x, iterations=2, origin=1), ndi.binary_erosion(x, iterations=2, brute_force=True), ndi.binary_erosion(x, iterations=2, axes=0)))
            for y in (x.astype(float), np.where(x, np.nan, -0.0), x.astype("u1") * 7, np.asfortranarray(x), x[..., ::-1]):
                check(lambda: (ndi.label(y), ndi.binary_erosion(y, iterations=2), ndi.distance_transform_edt(y)))
            check(lambda: (ndi.label(x, output=np.int64), ndi.label(x, output=np.uint8), ndi.binary_erosion(x, iterations=2, output=np.int8)))


@pytest.mark.parametrize("shape", PLANES)
def test_distances_to_the_outside(shape):
    r = np.random.default_rng(71)
    d = len(shape)
    one = np.ones(shape, bool)
    one[(0,) * d] = False
    for x in (one, one[(slice(None, None, -1),) * d].copy(), np.ones(shape), *(_blobs(r, shape, share) for share in (0.1, 0.5, 0.95)), *(r.random(shape) < share for share in (0.5, 0.9, 0.999))):
        check(lambda: ndi.distance_transform_edt(x))
        check(lambda: ndi.distance_transform_edt(x, return_indices=True))
        for sampling in (0.3, 1, [1.7, 0.2, 3, 1.1][:d], [0.1] * d, (2,) * d, -1.0, 0, [1.0] * (d + 1), np.full(d, 0.4), [np.inf] * d):
            check(lambda: ndi.distance_transform_edt(x, sampling))
            check(lambda: ndi.distance_transform_edt(x, sampling, False, True))
        check(lambda: ndi.distance_transform_edt(x, return_distances=False))
        far, near = np.empty(shape), np.empty((d, *shape), np.int32)
        check(lambda: (ndi.distance_transform_edt(x, distances=far), far.copy(), ndi.distance_transform_edt(x, None, False, True, indices=near), near.copy()))


@pytest.mark.parametrize("shape", PLANES)
def test_sums_of_regions(shape):
    r = np.random.default_rng(72)
    labels, _ = ndi.label(_blobs(r, shape, 0.4))
    x = r.normal(size=shape)
    every = [labels, labels.astype(np.int64), r.integers(0, 3, shape), r.integers(0, x.size, shape), labels.astype("u1"), labels - 1, labels * 10**6, labels * 1.0, np.asfortranarray(labels), np.zeros(shape, int)]
    for where in every:
        for y in (x, x.astype("f4"), (x * 9).astype(int), (x * 9).astype("i1"), x > 0, (x * 9).astype("u8"), x + 1j, np.where(x > 3, np.nan, x), np.where(x > 1, np.inf, x)):
            for index in (np.arange(1, labels.max() + 1), [2, 0, -1, 10**7, 2], [[1, 2], [3, 1]], 1, None, [], [1.0, 2.5], (1, 2)):
                check(lambda: (ndi.sum_labels(y, where, index), ndi.mean(y, where, index)))
                check(lambda: ndi.center_of_mass(y, where, index))
                check(lambda: ndi.variance(y, where, index))
    check(lambda: (ndi.sum_labels(x), ndi.mean(x), ndi.center_of_mass(x)))
    check(lambda: ndi.mean(x[:1], labels, [1, 2]))


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_convolution_of_lines(mode):
    r = np.random.default_rng(68)
    sizes = [((n,), (m,)) for n in (1, 7, 40, 1000, 1001, 4097, 30_000, 140_000) for m in (1, 2, 33, 900, 20_000)]
    sizes += [((k, 3000), (j, 700)) for k in (1, 2, 5, 40) for j in {1, k}] + [((2, 60_000), (1, 5000)), ((30, 12_000), (30, 11)), ((3, 1, 500), (3, 4, 60)), ((1, 4, 900), (3, 4, 60))]
    for one, two in sizes:
        a, b = r.normal(size=one), r.normal(size=two)
        for axes in (None, -1) if a.ndim > 1 else (None,):
            if axes is None and a.ndim > 2:
                continue
            check(lambda: signal.fftconvolve(a, b, mode, axes))
            check(lambda: signal.fftconvolve(b, a, mode, axes))
            if a.shape[-1] > 900:
                check(lambda: signal.oaconvolve(a, b, mode, axes))
        if a.ndim == 2:
            check(lambda: signal.fftconvolve(a.T, b.T, mode, 0))
            check(lambda: signal.fftconvolve(a[:, ::-2], np.asfortranarray(b), mode, 1))
            check(lambda: signal.fftconvolve(np.asfortranarray(a), b[:, ::3], mode, [1]))
    a = r.normal(size=5000)
    a[7] = np.nan
    check(lambda: signal.fftconvolve(a, a[::-1], mode))
    a[7] = 1e300
    check(lambda: signal.fftconvolve(a, a, mode))
    for x, y in ((a[7:900].astype("f4"), a[:7]), (a.astype(int), a), (a + 1j, a), (a, a[None])):
        check(lambda: signal.fftconvolve(x, y, mode))
    check(lambda: (signal.correlate(a[8:], a[8:900], mode), signal.convolve(a[8:], a[8:900], mode, "fft")))


@pytest.mark.parametrize("n", [1, 2, 3, 8, 77, 90, 1000, 1024, 9999, 10_000, 12_000, 20_000, 65_536, 90_000, 131_072, 150_000, 1_000_003 // 8])
def test_analytic_signals(n):
    r = np.random.default_rng(69)
    for x in (r.normal(size=n), r.normal(size=(2, n)), r.normal(size=(min(40, 1 + 400_000 // n), n)), np.zeros((3, n)), np.where(r.random(n) < 0.5, -0.0, 0.0)):
        check(lambda: signal.hilbert(x))
        if x.ndim == 2:
            check(lambda: signal.hilbert(x.T, axis=0))
            check(lambda: signal.hilbert(x[:, ::-1]))
        check(lambda: signal.hilbert(x, n + 5))
        check(lambda: signal.hilbert(x, max(1, n - n // 4)))
    x = r.normal(size=n)
    x[n // 2] = np.inf
    check(lambda: signal.hilbert(x))


@pytest.mark.parametrize("data", ["plain", "offset", "alike", "constant", "nan", "infinite", "huge", "tiny", "single", "ints", "fortran", "gaps", "zeros"])
def test_moments(data):
    r = np.random.default_rng(66)
    x = r.normal(size=(6, 70, 131))
    x = {
        "plain": lambda: x,
        "offset": lambda: x + 1e6,
        "alike": lambda: 1 + x * 1e-16,
        "constant": lambda: np.full(x.shape, 0.1),
        "nan": lambda: np.where(x > 4, np.nan, x),
        "infinite": lambda: np.where(x > 4, np.inf, x),
        "huge": lambda: x * 1e100,
        "tiny": lambda: x * 1e-200,
        "single": lambda: x.astype("f4"),
        "ints": lambda: (x * 9).astype(int),
        "fortran": lambda: np.asfortranarray(x),
        "gaps": lambda: x[:, ::2],
        "zeros": lambda: np.where(x > 0, 0.0, -0.0),
    }[data]()
    for y in (x, x[0], x[1, :, :1], x.reshape(-1), x[0, 0, :5]):
        for axis in range(-1, y.ndim - 1):
            for f in (stats.skew, stats.kurtosis):
                check(lambda: (f(y, axis=axis), f(y, axis=axis, bias=False)))
            check(lambda: (stats.moment(y, 3, axis=axis), stats.moment(y, 5, axis=axis), stats.moment(y, [1, 2, 4], axis=axis), stats.moment(y, 3, axis=axis, center=0.2)))
            check(lambda: (stats.describe(y, axis=axis)[2:]))
        check(lambda: (stats.kurtosis(y, axis=None), stats.skew(y, nan_policy="omit"), stats.jarque_bera(y)))
        check(lambda: stats.normaltest(y) if len(y) > 20 else None)


def test_warnings_point_to_the_caller():
    x = np.random.default_rng(67).normal(size=100)
    for f in (lambda: signal.welch(x), lambda: signal.csd(x, x), lambda: signal.csd(x, x + 1), lambda: signal.spectrogram(x + 1j), lambda: signal.stft(x), lambda: signal.stft(x + 1j)):
        seen = []
        for change in (turbosci.uninstall, turbosci.install):
            change()
            with warnings.catch_warnings(record=True) as told:
                warnings.simplefilter("always")
                f()
            seen.append([(str(w.message), w.filename, w.lineno) for w in told])
        assert seen[0] == seen[1] and seen[0]


def test_warnings_before_an_error():
    seen = []
    for change in (turbosci.uninstall, turbosci.install):
        change()
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            with pytest.raises(Exception) as error:
                signal.csd([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], nperseg=64, detrend="none such")
        seen.append((type(error.value), str(error.value), [(str(w.message), w.filename, w.lineno) for w in told]))
    assert seen[0] == seen[1] and seen[0][2]


@pytest.mark.parametrize("weights", ([-0.0], [1, 1, -0.0], [-0.0, 1, 1], [1, -0.0, 1], [2, -0.0], [0.0, -1, 0.0], [-1, 0, 1], [0.0]))
def test_weights_of_zero(weights):
    """The sign of a zero is the one that scipy's sum gives."""
    x = np.random.default_rng(68).choice([0.0, -0.0, 1.0, -1.0], (130, 140), p=[0.45, 0.45, 0.05, 0.05])
    for kind in "df":
        for f in (ndi.correlate1d, ndi.convolve1d):
            for axis in (0, 1):
                check(lambda: f(x.astype(kind), np.array(weights, float), axis=axis, mode="nearest"))
        check(lambda: ndi.correlate(x.astype(kind), np.array(weights, float)[None]))


@pytest.mark.skipif(AVX512 or not OURS, reason="numpy takes powers from another library")
def test_powers_near_the_middle_of_two_numbers():
    """Cubes and fourth powers of numbers with few digits, of whole ones and of
    all sizes: exact, or close to where rounding turns."""
    r = np.random.default_rng(73)
    some = [np.arange(-600, 600) * 1.0, np.round(r.normal(size=60_000), 3), r.normal(size=300_000), np.exp(r.uniform(-300, 170, 60_000)) * r.choice([-1, 1], 60_000), 2.0 ** np.arange(-300, 250)]
    some.append(np.concatenate([(1 + np.arange(20_000) * 2.0**-k) for k in (17, 26, 35, 52)]))
    for x in some:
        lines = np.repeat(x[:, None], 2, axis=1)  # a sum of two alike keeps every bit
        for order in (3, 4, 5):
            with np.errstate(all="ignore"):
                expected = np.mean(lines ** np.asarray(order, float), axis=1)
            right = np.isfinite(expected)
            for y, axis in ((lines[right], 1), (lines[right].T.copy(), 0)):
                found = turbosci.stats._own_moment(y, order, axis, np.zeros((len(expected[right]), 1) if axis else (1, len(expected[right]))))
                assert found is None and not (np.abs(y) > 1).any() or found.tobytes() == expected[right].tobytes()


@pytest.mark.parametrize("n", [1, 2, 3, 5, 300, 1000, 4097, 60_000, 700_001])
def test_bootstrap(n):
    r = np.random.default_rng(74)
    x, y = r.normal(size=n), r.normal(size=2 * n + 1)
    mean = lambda *samples, axis: sum(k * s.mean(axis=axis) for k, s in enumerate(samples, 1))
    count = max(3, min(999, 400_000 // n))
    for seed in (1, 2):

        def run(*samples, bits=np.random.PCG64, method="percentile", **kwargs):
            rng = np.random.Generator(bits(seed))
            rng.integers(0, 9, seed, dtype=np.uint32)  # half of 64 bits is left, or not
            made = stats.bootstrap(samples, mean, n_resamples=count, rng=rng, method=method, **kwargs)
            return made.bootstrap_distribution, made.confidence_interval.low, made.standard_error, repr(rng.bit_generator.state), rng.random(3)

        check(lambda: run(x))
        check(lambda: run(x, y, batch=7))
        check(lambda: run(x.astype("f4")))
        check(lambda: run(np.arange(n), x[::-1]))
        check(lambda: run(x, y[:n], paired=True))
        check(lambda: run(np.stack([x, y[:n]]), axis=1))
        for bits in (np.random.PCG64DXSM, np.random.MT19937, np.random.Philox):
            check(lambda: run(x, bits=bits))
        if n < 1500:
            check(lambda: run(x, method="BCa"))
    check(lambda: stats.bootstrap((x,), np.mean, n_resamples=5, method="percentile", rng=np.random.RandomState(3)).bootstrap_distribution)


@pytest.mark.parametrize("n", [2, 3, 5, 17, 64, 65, 130, 400, 1100])
@pytest.mark.parametrize("method", ["single", "complete", "average", "weighted", "ward", "centroid", "median"])
def test_trees(method, n):
    r = np.random.default_rng(75)
    points = [r.normal(size=(n, 3)), r.integers(0, 4, (n, 2)) * 1.0, np.arange(n)[:, None] * 1.0, np.zeros((n, 1)), r.normal(size=(n, 2)) * 1e-170, r.normal(size=(n, 2)) * 1e153]
    for x in points:
        check(lambda: hierarchy.linkage(x, method))
    pairs = distance.pdist(points[0], "cityblock")
    check(lambda: hierarchy.linkage(pairs, method))
    check(lambda: hierarchy.linkage(np.round(pairs), method))
    every_other = r.random(len(pairs) * 2)[::2]
    check(lambda: hierarchy.linkage(every_other, method))
    check(lambda: hierarchy.linkage(pairs.astype("f4"), method, optimal_ordering=n < 200))
    check(lambda: hierarchy.linkage(np.where(pairs > 3, np.nan, pairs), method))


def _reused(made):
    """A function that gives the same array each time."""

    def f(t, y):
        made[:] = -y * t + 1
        return made

    return f


SYSTEMS = {
    "tuple": lambda t, y: (y[1], -y[0]),
    "list": lambda t, y: [y[1] * 1, float(-y[0])],
    "ints": lambda t, y: (1, -2),
    "large ints": lambda t, y: (1 << 60, 3),
    "mixed": lambda t, y: (y[1], np.float32(0.3)),
    "bools": lambda t, y: (True, y[0]),
    "array": lambda t, y: np.array([y[1], -y[0]]),
    "f4": lambda t, y: np.array([y[1], -y[0]], "f4"),
    "same": lambda t, y: y,
    "view": lambda t, y: np.stack([y, -y])[::-1, 0],
    "matrix": lambda t, y: np.asmatrix(y * -1.0),
    "one": lambda t, y: 1.5,
    "one in a list": lambda t, y: [2.0],
    "too many": lambda t, y: (1.0, 2.0, 3.0),
    "text": lambda t, y: ("a", "b"),
    "none": lambda t, y: None,
    "overflow": lambda t, y: (y[0] * 1e200, y[1] ** 3),
    "nan": lambda t, y: (y[0], np.nan if t > 0.5 else 1.0),
    "error": lambda t, y: (y[0], 1 / (t < 0.5)),
    "in place": lambda t, y: y.__imul__(0.5),
    "time": lambda t, y: (np.sin(t), t),
}


@pytest.mark.parametrize("method", ["RK45", "RK23", "DOP853"])
@pytest.mark.parametrize("name", SYSTEMS)
def test_initial_value_problems(method, name):
    f = SYSTEMS[name]
    for span in ((0, 2), (3.0, 1.5), (0, 0)):
        for kwargs in (
            {},
            {"t_eval": np.linspace(*span, 50), "rtol": 1e-7},
            {"dense_output": True, "atol": [1e-3, 1e-9]},
            {"max_step": 0.1, "first_step": 0.05 if span[0] != span[1] else None},
            {"events": lambda t, y: y[0] - 0.3, "atol": 0},
        ):
            seen = []

            def noted(t, y):
                seen.append((type(t), float(t), type(y), y.dtype, y.shape, y.flags.owndata, y.flags.writeable, y.copy()))
                if len(seen) == 3000:  # with NaN scipy goes on for ever
                    raise EOFError
                return f(t, y)

            def run():
                seen.clear()
                try:
                    made = integrate.solve_ivp(noted, span, [1, 0.5], method, **kwargs)
                except EOFError:
                    return [s[:7] for s in seen], *(s[7] for s in seen)
                at = (made.sol(np.linspace(*span, 7)), made.sol(span[0]), made.sol([1, 2])) if made.sol else ()
                events = (*made.t_events, *made.y_events) if made.t_events else ()
                return made.t, made.y, made.nfev, made.status, made.message, [s[:7] for s in seen], *(s[7] for s in seen), *at, *events

            check(run)


@pytest.mark.parametrize("method", ["RK45", "RK23", "DOP853"])
def test_steps_of_solvers(method):
    kind = getattr(integrate, method)

    def run(f, y0, end=1.0, change=lambda s: None, kind=kind, **kwargs):
        solver, made = kind(f, 0, y0, end, **kwargs), []
        change(solver)
        while solver.status == "running" and len(made) < 200:
            message = solver.step()
            made += [solver.t, type(solver.t), solver.y, solver.f, solver.h_abs, type(solver.h_abs), solver.h_previous, solver.y_old, solver.nfev, solver.step_size, message, solver.K.copy()]
        return tuple(made)

    for n in (1, 2, 3, 4, 7, 8, 33, 300, 5000):
        y0 = np.linspace(-1, 1, n)
        check(lambda: run(lambda t, y: np.cos(y) - t, y0))
        check(lambda: run(lambda t, y: (np.cos(y) - t).tolist(), y0, rtol=1e-6))
        check(lambda: run(_reused(np.empty(n)), y0, 4.0))
        check(lambda: run(lambda t, y: np.cos(y) - t, y0, vectorized=True))
    check(lambda: run(lambda t, y: 1j * y, [1 + 0j, 2]))
    check(lambda: run(lambda t, y: y * y, [1.0, 3], 2.0))
    check(lambda: run(lambda t, y: -y, np.linspace(0, 1, 8)[::2]))
    check(lambda: run(lambda t, y: (y[1], -y[0]), [1.0, 0], change=lambda s: setattr(s, "fun", lambda t, y: y * 2.0)))
    check(lambda: run(lambda t, y: (y[1], -y[0]), [1.0, 0], change=lambda s: setattr(s, "h_abs", 1e-3)))
    check(lambda: run(lambda t, y: (y[1], -y[0]), [1.0, 0], change=lambda s: setattr(s, "K", s.K.copy())))

    class Strict(kind):
        def _estimate_error_norm(self, K, h, scale):
            return super()._estimate_error_norm(K, h, scale) * 2

    check(lambda: run(lambda t, y: (y[1], -y[0]), [1.0, 0], kind=Strict))


def test_solvers_are_let_go():
    turbosci.install()
    solver = integrate.RK45(lambda t, y: (y[1], -y[0]), 0, [1.0, 0], 1)
    solver.step()
    left = weakref.ref(solver)
    del solver
    gc.collect()
    assert left() is None


@pytest.mark.parametrize("shape", [(5000,), (1, 1100), (300, 401), (31, 40, 53), (0, 5), (3, 2, 5, 60)])
def test_boxes(shape):
    r = np.random.default_rng(79)
    spots = ndi.label(_blobs(r, shape, 0.3))[0] if 0 not in shape else np.zeros(shape, np.int32)
    for labels in (spots, r.integers(-2, 30, shape), r.integers(0, 2000, shape), np.zeros(shape, int), spots.T, spots.astype("u1"), spots * 1.0, np.full(shape, -1)):
        for most in (0, 7, 5000, -1, np.int32(9)):
            check(lambda: ndi.find_objects(labels, most))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 65, 66, 67, 130, 1000, 100_003])
def test_peaks(n):
    r = np.random.default_rng(78)
    level = np.repeat(r.integers(0, 3, n), 3)[:n]
    holes = r.normal(size=n)
    holes[::7] = np.nan
    holes[3::11] = np.inf
    for x in (r.normal(size=n), r.integers(0, 4, n), level, level.astype("f4"), np.zeros(n), np.arange(n), holes, r.normal(size=2 * n)[::2], np.minimum(np.sin(np.arange(n) / 20), 0.8)):
        check(lambda: signal._peak_finding._local_maxima_1d(np.asarray(x, "f8")))
        for kwargs in ({}, {"height": 0.5, "distance": 5}, {"plateau_size": 2}, {"prominence": 1, "width": 2} if n < 2000 else {}, {"threshold": 0.1}):
            check(lambda: (lambda found: (found[0], *found[1], *found[1].values()))(signal.find_peaks(x, **kwargs)))


def _curve(t, a, b, c, d):
    return a * np.exp(-b * t) * np.cos(c * t) + d


def _peak(t, a, b, c):
    return a * np.exp(-(((t - b) / c) ** 2))


@pytest.mark.parametrize("n", [4, 5, 30, 199, 201, 600, 5000, 40_000])
def test_curve_fit(n):
    r = np.random.default_rng(76)
    t = np.linspace(0, 10, n)
    for noise in (0, 1e-9, 0.1):
        y = _curve(t, 2.5, 0.3, 4.0, 0.5) + r.normal(0, 1, n) * noise
        for p0 in ([2, 0.2, 3.9, 0], [1, 1, 1, 1], [0, 0, 0, 0]):
            check(lambda: optimize.curve_fit(_curve, t, y, p0=p0, full_output=True, maxfev=300)[:2])
        check(lambda: optimize.curve_fit(_curve, t, y, p0=[2, 0.2, 3.9, 0], sigma=1 + t, ftol=1e-12))
        for p0 in ([1, 5, 1], [1, 5.0, 0.01], [1e-30, 5, 1], [1e200, 5, 1], [1, 5, 0], [1, 50, 0.1]):
            y = _peak(t, 3, 4.7, 0.8) + r.normal(0, 1, n) * noise
            check(lambda: optimize.curve_fit(_peak, t, y, p0=p0))
    check(lambda: optimize.curve_fit(lambda t, a: a * t, t, t * 2))
    check(lambda: optimize.curve_fit(lambda t, a, b: a * t + b * t, t, t * 2 + 1))


@pytest.mark.parametrize("m, n", [(3, 3), (40, 7), (40, 8), (250, 7), (900, 8), (900, 9), (3000, 17), (20_000, 20)])
def test_least_squares(m, n):
    r = np.random.default_rng(77)
    a, b, start = r.normal(size=(m, n)), r.normal(size=m), r.normal(size=n)
    a[:, n // 2] *= 1e-12
    uneven = a.copy()
    uneven[:, 1] = uneven[:, 0] + uneven[:, 1] * 1e-9
    room = np.empty(m)

    def reused(x):
        np.subtract(np.sin(a @ x), b, out=room)
        return room

    for f, args in (
        (lambda x: a @ x - b, ()),
        (lambda x: np.tanh(a @ x) - b, ()),
        (lambda x, c, d: uneven @ x * c - b * d, (2, 1.5)),
        (lambda x: (a @ x - b).tolist(), ()),
        (lambda x: (a @ x - b).astype("f4"), ()),
        (lambda x: np.zeros(m) + x[0], ()),
        (lambda x: a @ x * 1e160, ()),
        (lambda x: a @ x * 1e-170, ()),
        (lambda x: np.where(x[0] < start[0], np.nan, a @ x), ()),
        (lambda x: np.log(a @ x), ()),
        (reused, ()),
    ):
        seen = []

        def noted(x, *args):
            seen.append(x.copy())
            return f(x, *args)

        def run():
            seen.clear()
            x, cov, info, message, code = optimize.leastsq(noted, start, args, full_output=True)
            return x, cov, info["fvec"], info["nfev"], info["fjac"], info["ipvt"], info["qtf"], message, code, *seen

        check(run)
        check(lambda: optimize.leastsq(f, start, args, maxfev=n + 3, epsfcn=1e-9, factor=0.5))
        check(lambda: optimize.leastsq(f, start, args, diag=np.arange(1.0, n + 1)))


def test_least_squares_errors():
    t = np.arange(50.0)
    calls = []

    def changing(x):
        calls.append(1)
        return t[: 50 - (len(calls) > 4)] * x[0]

    def failing(x):
        calls.append(1)
        return t * x[0] if len(calls) < 6 else 1 / 0

    def deep(x):
        calls.append(1)
        return t * x[0] if len(calls) < 6 else (t * x[0])[:, None]

    for f in (changing, failing, deep, lambda x: (t * x[0])[:, None], lambda x: 1.0, lambda x: "text", lambda x: None):
        for start in (1.0, [1.0], [1.0, 2.0], [], np.array([1, 2])):
            check(lambda: (calls.clear(), optimize.leastsq(f, start))[1])
    check(lambda: optimize.leastsq(lambda x: t * x[0], 1.0, ftol=-1.0))
    check(lambda: optimize.leastsq(lambda x: t * x[0] - 3, 1.0, maxfev=1))
    check(lambda: optimize.leastsq(lambda x: t * x[0] - 3, 1.0, Dfun=lambda x: t[:, None]))


def test_smirnov():
    r = np.random.default_rng(80)
    for n in (1, 5, 199, 200, 201, 1000, 1024, 4999, 25_000, 100_003, 999_999, 1_000_000, 1_000_001):
        few = n > 20_000
        near = np.sqrt(np.concatenate([r.uniform(0.1, 60, 0 if few else 12), [18] if few else [2.2, 18]]) / n)
        for x in (*near[near < 1], 0.0, 1.0, 1 / n, 0.5, 1 - 1 / n, np.nan, *(() if few else (3 / n, 4 / n))):
            x = float(x)
            expected = special.smirnov(n, x)
            if n >= 200 and 4.1 / n < x < np.sqrt(38 / n) and n <= 1e6:
                assert _core.smirnov(n, x) == expected
            if n < 1e5:
                check(lambda: stats._ksstats.kolmogn(n, x, cdf=False))
                check(lambda: stats._ksstats.kolmogn(n, x))
    for m, n in ((300, 500), (40_000, 30_000)):
        a, b = r.normal(size=m), r.normal(0.03, 1, n)
        check(lambda: tuple(stats.ks_2samp(a, b, method="asymp")))
        check(lambda: tuple(stats.ks_2samp(a, b, "less", method="asymp")))
        check(lambda: tuple(stats.kstest(a, "norm")))
    check(lambda: stats._ksstats.kolmogn([5, 300, 3000], [[0.1], [0.05]], cdf=False))


def _kde(d, n=700, **kwargs):
    r = np.random.default_rng(5)
    return stats.gaussian_kde(r.normal(size=(d, n)), **kwargs)


KDES = {
    "one": lambda x: _kde(1)(x[0]),
    "two": lambda x: _kde(2)(x[:2]),
    "three": lambda x: _kde(3)(x[:3]),
    "weights": lambda x: _kde(1, weights=np.arange(700.0))(x[0]),
    "log": lambda x: _kde(2, bw_method=0.1).logpdf(x[:2]),
    "single": lambda x: _kde(1)(x[0].astype("f4")),
    "wrong": lambda x: _kde(2)(x[:3]),
    "holes": lambda x: _kde(1)(np.where(x[0] > 1, np.nan, x[0])),
}


@pytest.mark.parametrize("name", KDES)
def test_kde(name):
    x = np.random.default_rng(6).normal(size=(3, 4001))
    check(lambda: KDES[name](x))
    check(lambda: KDES[name](np.asfortranarray(x)))
    check(lambda: KDES[name](x[:, :1]))


GRID = np.linspace(0, 1, 41)
LINE, PLANE, SOLID = (np.random.default_rng(7).normal(size=(41,) * d) for d in (1, 2, 3))
CLOUD = np.random.default_rng(8).random((500, 2))
INTERPOLATORS = {
    "interp1d": lambda x: interpolate.interp1d(GRID, LINE)(x[:, 0]),
    "interp1d_fill": lambda x: interpolate.interp1d(GRID, LINE, bounds_error=False, fill_value=(5, 6))(x * 1.2 - 0.1),
    "interp1d_out": lambda x: interpolate.interp1d(GRID, LINE)(x * 1.2 - 0.1),
    "interp1d_extend": lambda x: interpolate.interp1d(GRID, LINE, fill_value="extrapolate")(x * 1.2 - 0.1),
    "interp1d_rows": lambda x: interpolate.interp1d(GRID, PLANE)(x[:, 0]),
    "interp1d_cubic": lambda x: interpolate.interp1d(GRID, LINE, "cubic")(x[:, 0]),
    "interp1d_nearest": lambda x: interpolate.interp1d(GRID, LINE, "nearest")(x[:, 0]),
    "grid": lambda x: interpolate.RegularGridInterpolator((GRID, GRID), PLANE)(x[:, :2]),
    "grid_3": lambda x: interpolate.RegularGridInterpolator((GRID,) * 3, SOLID)(x),
    "grid_rows": lambda x: interpolate.RegularGridInterpolator((GRID,) * 2, SOLID)(x[:, :2], "nearest"),
    "grid_nearest": lambda x: interpolate.RegularGridInterpolator((GRID,) * 3, SOLID, "nearest")(x),
    "grid_out": lambda x: interpolate.RegularGridInterpolator((GRID,) * 3, SOLID)(x * 1.2 - 0.1),
    "grid_fill": lambda x: interpolate.RegularGridInterpolator((GRID,) * 3, SOLID, bounds_error=False)(x * 1.2 - 0.1),
    "grid_extend": lambda x: interpolate.RegularGridInterpolator((GRID,) * 3, SOLID, bounds_error=False, fill_value=None)(x * 1.2 - 0.1),
    "grid_cubic": lambda x: interpolate.RegularGridInterpolator((GRID,) * 2, PLANE)(x[:, :2], "cubic"),
    "grid_wrong": lambda x: interpolate.RegularGridInterpolator((GRID,) * 2, PLANE)(x),
    "grid_method": lambda x: interpolate.RegularGridInterpolator((GRID,) * 2, PLANE)(x[:, :2], "nope"),
    "interpn": lambda x: interpolate.interpn((GRID,) * 3, SOLID * 1j, x),
    "nearest": lambda x: interpolate.NearestNDInterpolator(CLOUD, PLANE[0].repeat(13)[:500])(x[:, :2]),
    "nearest_pair": lambda x: interpolate.NearestNDInterpolator(CLOUD, SOLID.reshape(-1, 1)[:500])(x[:, 0], x[:, 1]),
    "nearest_bound": lambda x: interpolate.NearestNDInterpolator(CLOUD, np.arange(500))(x[:, :2], distance_upper_bound=0.01),
    "griddata": lambda x: interpolate.griddata(CLOUD, np.arange(500), x[:, :2], "nearest"),
}


@pytest.mark.parametrize("data", ["plain", "holes", "single", "fortran", "few"])
@pytest.mark.parametrize("name", INTERPOLATORS)
def test_interpolate(name, data):
    x = np.random.default_rng(9).random((70_001, 3))
    if data == "holes":
        x[::333] = np.nan
    x = {"single": x.astype("f4"), "fortran": np.asfortranarray(x), "few": x[:50]}.get(data, x)
    check(lambda: INTERPOLATORS[name](x))


KNOTS = {
    "even": np.linspace(-1, 3, 50),
    "two": np.array([0.0, 1.0]),
    "twice": np.array([0.0, 0.0, 0.5, 0.5, 0.5, 2.0, 2.0]),
    "skewed": np.array([0.0, 1e-300, 1e-200, 1e-100, 1e-9, 1e-8, 1e-7, 1e-6, 0.1, 1.0]),
    "wide": np.array([-1e308, 0.0, 1e308]),
    "far": np.array([-np.inf, 0.0, 1.0, np.inf]),
    "many": np.sort(np.random.default_rng(26).random(40_000)),
    "ints": np.arange(9),
    "same": np.zeros(4),
}


@pytest.mark.parametrize("knots", KNOTS)
@np.errstate(all="ignore")
def test_straight_lines(knots):
    at, r = KNOTS[knots], np.random.default_rng(27)
    low, high = np.nan_to_num(at[[0, -1]].astype(float), posinf=9.0, neginf=-9.0)
    x = np.concatenate([low + (high / 2 - low / 2) * 2 * r.random(20_000), np.tile(at, 20_000 // at.size + 1), np.nextafter(at, 9.0), np.nextafter(at, -9.0)])
    r.shuffle(x)
    wide = np.concatenate([x, [high + 1.0, low - 1.0, np.nan, -np.nan, np.inf, -np.inf, -0.0]])
    for y in (r.normal(size=at.size), r.integers(0, 3, at.size), r.choice([0.0, 1.0, np.inf, -np.inf], at.size), np.where(r.random(at.size) < 0.3, np.nan, 1.0)):
        for fill in (np.nan, 4, (1, 2.5), (np.array(3.0), np.array([4])), "extrapolate"):
            for given in (wide, np.sort(wide), np.sort(wide)[: wide.size - 3], np.repeat(np.sort(x[::9]), 9)):
                check(lambda: interpolate.interp1d(at, y, bounds_error=False, fill_value=fill)(given))
        for given in (x, np.sort(x), np.sort(x)[::-1], x[::-1], x.astype("f4"), wide, np.sort(wide), wide.reshape(-1, 1)):
            check(lambda: interpolate.interp1d(at, y)(given))
    check(lambda: interpolate.interp1d(at[::-1], np.arange(at.size))(x))
    check(lambda: interpolate.interp1d(at, np.arange(at.size) * 1j)(x))


EDGES = [0.0, -0.0, 1e-310, 1e200, -1e200, 1e-200, np.inf, -np.inf, np.nan, 1.0, -1.0]


@pytest.mark.parametrize("metric", sorted(turbosci.distance.OWN))
def test_own_distances(metric, way):
    r = np.random.default_rng(10)
    for width in (*range(1, 20), 33, 3000):
        rows = 60_000 // (width + 20)
        x, y = r.normal(size=(rows, width)), r.normal(size=(rows + 5, width))
        y[:9] = x[:9] * r.choice([1, -3, 0.1], (9, 1))  # cosines of about one
        check(lambda: distance.pdist(x, metric))
        check(lambda: distance.cdist(x, y, metric))
    x = r.choice(EDGES, (1200, 6))
    check(lambda: distance.pdist(x, metric))
    check(lambda: distance.cdist(x, x[::-2], metric))


ORDERS = [(1, 2), (2, 1), (2, 2), (5, 3), (3, 5), (1, 16), (16, 16), (17, 2)]


@pytest.mark.parametrize("scale", [1.0, -2.5, 0.0])
@pytest.mark.parametrize("up,down", ORDERS)
def test_own_filter(up, down, scale):
    r = np.random.default_rng(11)
    b, a = r.normal(size=up), r.normal(size=down) / 8
    a[0] = scale
    edges = r.choice(EDGES, (301, 263))
    for x in (X, X[:9], X[:, :3], X[:300].reshape(20, 15, 601), CUBE.astype(float), edges, X[:, ::2]):
        check(lambda: signal.lfilter(b, a, x))
        check(lambda: signal.lfilter(b.astype("f4"), a, x, axis=0))
    check(lambda: signal.lfilter(b * 1j, a, X))
    check(lambda: signal.lfilter(np.zeros(0), a, X))


@pytest.mark.parametrize("sections", [1, 2, 5])
def test_own_sections(sections):
    r = np.random.default_rng(12)
    sos = r.normal(size=(sections, 6)) / 4
    sos[:, 3] = 1
    edges = r.choice(EDGES, (301, 263))
    for x in (X, X[:9], X[:, :3], X[:300].reshape(20, 15, 601), edges, X[0]):
        state = r.normal(size=(sections, *x.shape[:-1], 2))
        check(lambda: signal.sosfilt(sos, x))
        check(lambda: signal.sosfilt(sos, x, zi=state))
        check(lambda: signal.sosfilt(sos, x, axis=0))


@pytest.mark.parametrize("d", [1, 2, 3, 5])
def test_own_density(d):
    r = np.random.default_rng(13)
    for n, m in ((300, 511), (301, 513), (2000, 5000), (9, 20_001)):
        weights = r.random(n)
        density = stats.gaussian_kde(r.normal(size=(d, n)) * 10.0 ** r.uniform(-3, 3, (d, 1)), weights=weights)
        spots = density.resample(m, seed=1) * 1.5
        check(lambda: density(spots))
        spots[0, 7] = np.inf
        check(lambda: density(spots))
        check(lambda: density(spots * 0 + 1e160))


@pytest.mark.parametrize("d", [3, 4, 6, 7])
def test_own_grid(d):
    r = np.random.default_rng(14)
    shape = (2, 9, 5, 3, 2, 4, 2)[:d]
    even = [np.linspace(-1, 2, n) for n in shape]
    ragged = [np.sort(r.normal(size=n) ** 3) for n in shape]
    for grid in (even, ragged, [g[::-1] for g in even]):
        for values in (r.normal(size=shape), np.asfortranarray(r.normal(size=shape)), r.normal(size=shape).astype("f4"), r.normal(size=(*shape, 2))):
            low, high = np.array([(min(g), max(g)) for g in grid]).T
            x = low + (high - low) * r.random((20_000, d))
            for k, g in enumerate(grid):
                x[: 5 * len(g) : 5, k] = g  # on the lines
            wide = x * 1.3 - 0.1
            wide[70:90, 1] = r.choice(EDGES, 20)
            check(lambda: interpolate.RegularGridInterpolator(grid, values)(np.clip(x, low, high)))
            check(lambda: interpolate.RegularGridInterpolator(grid, values)(wide))
            for fill in (None, np.nan, 5, 2.5):
                check(lambda: interpolate.RegularGridInterpolator(grid, values, bounds_error=False, fill_value=fill)(wide))


def test_own_loops_are_trusted_or_left(monkeypatch):
    """What runs where a compiler made scipy round in another way."""
    monkeypatch.setattr(turbosci._common, "trusted", lambda name, same, *when: False)
    for module in (turbosci.cluster, turbosci.distance, turbosci.image, turbosci.interpolate, turbosci.regions, turbosci.segments, turbosci.signal, turbosci.stats):
        monkeypatch.setattr(module, "trusted", lambda name, same, *when: False)
    for metric in turbosci.distance.OWN:
        check(lambda: (distance.pdist(P, metric), distance.cdist(A, B, metric)))
    for axis in (0, 1):
        check(lambda: (signal.lfilter([1, 0.2], [1, -0.5, 0.2], X, axis=axis), signal.sosfiltfilt(SOS, X, axis)))
    check(lambda: (KDES["one"](SPOTS[:4000].T), KDES["two"](SPOTS[:4000].T)))
    check(lambda: INTERPOLATORS["grid_3"](SPOTS))
    for name in FILTERS:
        check(lambda: FILTERS[name](X, "mirror"))


@pytest.mark.skipif(not OURS, reason="compilers for other processors may fuse a * b + c, and Windows lacks some loops")
def test_own_loops_run():
    turbosci.install()
    turbosci._common._trusted.clear()
    for metric in turbosci.distance.OWN:
        distance.pdist(P, metric)
    signal.sosfilt(SOS, X), signal.lfilter([1, 0.2], [1, -0.5], X), fft.fft(X[:200, :200])
    KDES["one"](SPOTS[:4000].T), INTERPOLATORS["grid_3"](SPOTS)
    signal.filtfilt([1, 0.2], [1, -0.5], X), signal.sosfiltfilt(SOS, X), signal.resample_poly(X, 3, 2, axis=1), signal.medfilt2d(X, 3)
    stats.rankdata(X, axis=1)
    for name in ("correlate1d", "uniform1d", "extreme1d", "spline", "rank", "footprint", "correlate", "zoom", "affine"):
        WAYS[name](X, "mirror")
    names = "sections recursion fourier upfirdn ranks density linear medfilt2d spline_filter1d rank_filter correlate zoom_shift geometric_transform".split()
    names += ["correlate1d correlate", "uniform_filter1d uniform", "min_or_max_filter1d minimum", "min_or_max_filter1d maximum", "min_or_max_filter 0", "min_or_max_filter 1"]
    expected = dict.fromkeys([*turbosci.distance.OWN, *names], True)
    if platform.system() == "Darwin":  # its compiler sums the products in another order
        expected.update((name, turbosci._common._trusted[name]) for name in ("cosine", "correlation"))
    assert turbosci._common._trusted == expected


CASCADES = {
    "quick": signal.butter(4, [0.2, 0.4], "bandpass", output="sos"),
    "some_slow": signal.butter(2, 0.05, output="sos"),
    "slow": signal.butter(4, [0.003, 0.2], "bandpass", output="sos"),
    "steep": signal.ellip(8, 1, 80, 0.3, output="sos"),
    "one": signal.butter(1, 0.3, output="sos"),
    "odd": signal.butter(5, 0.3, output="sos"),
    "long": signal.butter(19, 0.4, output="sos"),
    "sums": np.array([[1.0, 0, 0, 1, -1, 0]]),
    "moving": np.array([[0.5, 0.2, 0.3, 1, 0, 0]] * 2),
}
RECURSIONS = {
    "notch": signal.iirnotch(0.2, 30),
    "mean": ([0.1], [1, -0.9]),
    "sums": ([1.0], [1, -1]),
    "butter": signal.butter(5, 0.3),
    "fifteen": (np.arange(16) / 99, [3, 0.1]),
}


def long_lines(n):
    """Lines on which states of a filter meet soon, late or never."""
    r = np.random.default_rng(51)
    t = np.arange(n)
    noise = r.normal(size=n)
    return {
        "noise": noise,
        "quiet": np.where((t // 5000) % 2, 0, noise),
        "steps": np.repeat(r.integers(-9, 9, n // 700 + 1), 700)[:n] * 1.0,
        "even": np.full(n, 0.7),
        "nan": np.where(t == 2 * n // 3, np.nan, noise),
        "zeros": np.where(t % 9000 < 4000, -0.0, 0.0),
    }


@pytest.mark.parametrize("n", [60, 1000, 70_001])
@pytest.mark.parametrize("name", [*CASCADES, *RECURSIONS])
def test_long_lines(name, n):
    """A line on its own, whole or in parts, and a few lines."""
    if name in CASCADES:
        runs = lambda x, axis=-1: (signal.sosfilt(CASCADES[name], x, axis), signal.sosfiltfilt(CASCADES[name], x, axis))
    else:
        runs = lambda x, axis=-1: (signal.lfilter(*RECURSIONS[name], x, axis), signal.filtfilt(*RECURSIONS[name], x, axis))
    for x in long_lines(n).values():
        check(lambda: runs(x))
        check(lambda: runs(x[::-2]))
    noise = np.random.default_rng(52).normal(size=(5, n))
    for lines in (2, 3, 5):
        check(lambda: runs(noise[:lines]))
        check(lambda: runs(noise[:lines].T, 0))


@pytest.mark.parametrize("dtype", ["f4", "i2", "u1", "?", "f8"])
def test_filters_of_other_numbers(dtype):
    x = (np.random.default_rng(53).normal(size=(3, 5000)) * 90).astype(dtype)
    for y in (x, x[0], x[:, ::3], x.T):
        for axis in range(y.ndim):
            check(lambda: (signal.sosfilt(SOS, y, axis), signal.sosfiltfilt(SOS, y, axis) if min(y.shape) > 40 else None))
            check(lambda: (signal.lfilter([1, 0.2], [1, -0.5], y, axis), signal.lfilter([1, 2], [1, 3], y, axis) if dtype != "?" else None))
            check(lambda: signal.sosfilt(SOS.astype("f4"), y, axis))


@pytest.mark.parametrize("name", ["quick", "slow", "odd"])
def test_states_of_long_lines(name):
    sos = CASCADES[name]
    for lines in (1, 2, 9):
        x = np.random.default_rng(54).normal(size=(lines, 60_000))
        start = np.random.default_rng(55).normal(size=(len(sos), lines, 2))
        check(lambda: signal.sosfilt(sos, x, zi=start))
        check(lambda: signal.sosfilt(sos, x[:, :50], zi=start))


@pytest.mark.parametrize("up, down", [(1, 1), (2, 1), (1, 3), (3, 2), (160, 441), (441, 160), (7, 1000)])
def test_resample_few_lines(up, down):
    r = np.random.default_rng(56)
    for n in (5, 300, 9000, 100_000):
        for lines in (1, 2, 3, 11):
            x = r.normal(size=(lines, n))
            h = r.normal(size=min(20 * max(up, down) + 1, 3 * n))
            check(lambda: (signal.upfirdn(h, x, up, down), signal.upfirdn(h[:3], x.T, up, down, axis=0)))
        check(lambda: signal.upfirdn(h, x[0], up, down))


@pytest.mark.parametrize("dtype", ["f8", "f4"])
@pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap"])
def test_means_of_few_lines(mode, dtype):
    r = np.random.default_rng(57)
    for n in (1030, 9001, 50_000):
        for lines in (1, 2, 9):
            x = r.normal(size=(lines, n)).astype(dtype)
            for size, origin in ((2, 0), (5, 2), (1024, -7), (3 * n if n < 2000 else 900, 0)):
                check(lambda: ndi.uniform_filter1d(x, size, mode=mode, cval=0.3 if dtype == "f8" else 0.5, origin=origin))
                check(lambda: _same(ndi.uniform_filter1d, x, size, mode=mode, origin=origin))


SECTIONS = [signal.butter(n, 0.2, output="sos") for n in (1, 4, 5, 8)]
LINES = {
    "sosfilt": lambda x, axis: tuple(signal.sosfilt(s, x, axis) for s in SECTIONS),
    "sosfilt_state": lambda x, axis: tuple(signal.sosfilt(s, x, axis, zi=np.ones([len(s)] + [2 if i == axis % x.ndim else n for i, n in enumerate(x.shape)])) for s in SECTIONS)[2],
    "sosfiltfilt": lambda x, axis: tuple(signal.sosfiltfilt(s, x, axis) for s in SECTIONS),
    "sosfiltfilt_pads": lambda x, axis: tuple(signal.sosfiltfilt(SECTIONS[1], x, axis, padtype=t, padlen=n) for t, n in (("even", None), ("constant", 7), (None, None), ("odd", 5))),
    "sosfilt_scaled": lambda x, axis: signal.sosfilt(SECTIONS[1] * 2, x, axis),
    "lfilter": lambda x, axis: tuple(signal.lfilter(b, a, x, axis) for b, a in (([1], [1, 0.5]), ([1, 2, 3], [2, 0.1]), (np.arange(16) / 99, [3, 0.1]), (np.arange(18) / 99, [3, 0.1]), ([1, 2], [0, 1, 0.5]), ([1, 2], 4), ([1j, 2], [1, 0.4]))),
    "filtfilt": lambda x, axis: tuple(signal.filtfilt(b, a, x, axis) for b, a in (([1.0], [1, 0.5]), ([1, 2, 3], [2, 0.1]), ([1, 2], [4]))),
    "filtfilt_gust": lambda x, axis: signal.filtfilt([1, 0.3], [1, 0.5], x, axis, method="gust"),
    "decimate": lambda x, axis: tuple(signal.decimate(x, 3, axis=axis, ftype=t, zero_phase=z) for t in ("iir", "fir") for z in (True, False)),
    "resample": lambda x, axis: tuple(signal.resample_poly(x, up, down, axis, padtype=t) for up, down in ((3, 2), (1, 4), (5, 1), (2, 7)) for t in ("constant", "line", "mean", "reflect")),
    "upfirdn": lambda x, axis: tuple(signal.upfirdn(h, x, up, down, axis) for h in ([1.0], [1, 2, 3], np.arange(30.0), [1, np.inf]) for up, down in ((1, 1), (3, 2), (2, 5))),
    "rankdata": lambda x, axis: tuple(stats.rankdata(x, m, axis=axis) for m in ("average", "min", "max", "dense", "ordinal")),
    "rankdata_nan": lambda x, axis: tuple(stats.rankdata(x, axis=axis, nan_policy=p) for p in ("omit", "propagate")),
    "mannwhitneyu": lambda x, axis: tuple(stats.mannwhitneyu(x, x[::-1] + 0.1, axis=axis, method="asymptotic")),
    "wilcoxon": lambda x, axis: tuple(stats.wilcoxon(x, axis=axis, method="asymptotic", zero_method=z).pvalue for z in ("wilcox", "pratt", "zsplit")),
    "kruskal": lambda x, axis: tuple(stats.kruskal(x, x * 1.1, axis=axis)),
    "friedman": lambda x, axis: tuple(stats.friedmanchisquare(x, x * 1.1, x[::-1], axis=axis)),
}
LINED = {
    "plain": X[:, :307],
    "single": X[:, :307].astype("f4"),
    "ties": np.round(X[:, :307] * 2) * 0.0 + np.round(X[:, :307]),
    "zeros": np.where(np.abs(X[:, :307]) < 0.7, np.copysign(0.0, X[:, :307]), X[:, :307]),
    "holes": np.where(rng.random((403, 307)) < 0.1, np.nan, X[:, :307]),
    "infinite": np.where(rng.random((403, 307)) < 0.1, np.copysign(np.inf, X[:, :307]), X[:, :307]),
    "wide": np.exp(X[:, :307] * 99),
    "close": 1 + np.sort(X[:, :307], axis=1)[:, ::-1] * 1e-15,
    "clustered": np.where(X[:, :307] > 0, 1e300, 1.0) + X[:, :307] * 1e-14,
    "cube": X[:60, :600].reshape(30, 40, 30),
    "fortran": np.asfortranarray(X[:, :307]),
    "short": X[:, :9].copy(),
}


@pytest.fixture(params=["cached", "streamed"])
def way(request):
    """Results that go through the caches, and those that go past them."""
    before = turbosci._core.stream_from(0 if request.param == "streamed" else 1 << 60)
    yield
    turbosci._core.stream_from(before)


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("data", LINED)
@pytest.mark.parametrize("name", LINES)
def test_line_loops(name, data, axis, way):
    check(lambda: LINES[name](LINED[data], axis))


FLOATS = {
    "plain": X[:, :307],
    "single": X[:, :307].astype("f4"),
    "zeros": np.where(np.abs(X[:, :307]) < 0.7, np.copysign(0.0, X[:, :307]), X[:, :307]),
    "ties": np.round(X[:, :307]),
    "holes": np.where(np.arange(307) % 97 == 5, np.nan, X[:, :307]),
    "infinite": np.where(np.arange(307) % 97 == 5, np.inf, X[:, :307]),
    "narrow": X[:400, :5].copy(),
    "flat": X[:3].copy(),
    "cube": X[:60, :600].reshape(30, 30, 40),
    "cube_single": X[:60, :600].reshape(30, 30, 40).astype("f4"),
    "tiny": X[:33, :32].copy(),
}
# Farther out, scipy reads memory that is not its own on Windows on ARM.
FAR = 1e9 if (platform.system(), platform.machine()) == ("Windows", "ARM64") else 1e300
WAYS = {
    "correlate1d": lambda x, m: tuple(ndi.correlate1d(x, w, a, mode=m, cval=0.5, origin=o) for a in range(x.ndim) for w, o in (([1, 2, 1], 0), ([-1, 0, 1], 1), ([0.1, 3, 2, 5], -1), (np.arange(17.0), 8))),
    "uniform1d": lambda x, m: tuple(ndi.uniform_filter1d(x, n, a, mode=m, cval=0.1, origin=o) for a in range(x.ndim) for n, o in ((1, 0), (2, -1), (9, 3), (41, 0))),
    "extreme1d": lambda x, m: tuple(f(x, n, a, mode=m, cval=0.1, origin=o) for f in (ndi.minimum_filter1d, ndi.maximum_filter1d) for a in range(x.ndim) for n, o in ((2, 0), (3, 1), (9, -4), (16, 0), (41, 7))),
    "both": lambda x, m: (ndi.sobel(x, 0, mode=m), ndi.sobel(x, 1, mode=m), ndi.prewitt(x, 0, mode=m), ndi.gaussian_filter(x, (1, 2, 3)[: x.ndim], order=(1, 0, 2)[: x.ndim], mode=m, cval=0.3)),
    "both_modes": lambda x, m: (ndi.gaussian_filter(x, 1, mode=[m] + ["constant"] * (x.ndim - 1), cval=2), ndi.maximum_filter(x, (3, 9, 2)[: x.ndim], mode=["wrap"] * (x.ndim - 1) + [m]), ndi.minimum_filter(x, (12, 3, 2)[: x.ndim], mode=m, origin=1)),
    "both_into": lambda x, m: (_out(ndi.gaussian_filter, x, 1, mode=m), _same(ndi.gaussian_filter, x, 1, mode=m), _same(ndi.sobel, x, mode=m), _same(ndi.maximum_filter, x, 5, mode=m), ndi.gaussian_filter(x, 1, output=np.float32, mode=m)),
    "gaussians": lambda x, m: tuple(ndi.gaussian_filter(x, s, mode=m) for s in (0.3, 3, 9)),
    "spline": lambda x, m: tuple(ndi.spline_filter1d(x, k, a, output=t, mode=m) for k in (2, 3, 4, 5) for a in range(x.ndim) for t in ("f8", "f4")),
    "rank": lambda x, m: tuple(ndi.rank_filter(x, k, size=n, mode=m, cval=-0.0) for k, n in ((0, 2), (2, 2), (4, 3), (-1, 3))),
    "median5": lambda x, m: ndi.median_filter(x, 5 if x.ndim == 2 else 3, mode=m),
    "median_modes": lambda x, m: ndi.median_filter(x, 3, mode=[m] + ["nearest"] * (x.ndim - 1)),
    "footprint": lambda x, m: tuple(f(x, footprint=ndi.generate_binary_structure(x.ndim, 1), mode=m, cval=9) for f in (ndi.minimum_filter, ndi.maximum_filter, ndi.median_filter)),
    "grey": lambda x, m: tuple(f(x, structure=np.random.default_rng(1).normal(size=(3,) * x.ndim), mode=m) for f in (ndi.grey_erosion, ndi.grey_dilation)),
    "correlate": lambda x, m: tuple(ndi.correlate(x, np.random.default_rng(n).normal(size=(n,) * x.ndim), mode=m, cval=0.3) for n in (1, 2, 3)),
    "zoom": lambda x, m: tuple(ndi.zoom(x, z, order=k, mode=m, cval=0.2, grid_mode=g) for z in (0.7, 1.9) for k in (1, 3) for g in (False, True)),
    "shift": lambda x, m: tuple(ndi.shift(x, z, order=k, mode=m, cval=0.2) for z in (0.5, -3.7, 40) for k in (1, 3)),
    "affine": lambda x, m: tuple(ndi.affine_transform(x, np.eye(x.ndim) + 0.1 * np.random.default_rng(4).normal(size=(x.ndim,) * 2), -2.2, order=k, mode=m, cval=7) for k in (1, 3)),
    "map": lambda x, m: tuple(ndi.map_coordinates(x, np.random.default_rng(5).uniform(-3, max(x.shape) + 2, (x.ndim, n)), order=k, mode=m) for n in (1024, 5003) for k in (1, 3)),
    "map_edges": lambda x, m: ndi.map_coordinates(x, np.resize([0, -0.0, -1, 1, 2, x.shape[0] - 1, x.shape[1] - 1, -1e-16, 0.5, FAR, -1e9, x.shape[0] - 1 + 1e-9], (x.ndim, 4001)), order=1, mode=m),
    "medfilt2d": lambda x, m: tuple(signal.medfilt2d(x.reshape(len(x), -1), n) for n in (1, 3, (5, 3), 7, 9)),
}


@pytest.mark.parametrize("mode", MODES[:-1])
@pytest.mark.parametrize("data", FLOATS)
@pytest.mark.parametrize("name", WAYS)
def test_image_loops(name, data, mode, way):
    if data == "holes" and name in ("map", "map_edges", "affine", "zoom", "shift"):
        pytest.skip("the splines spread NaN over whole rows; other tests have them")
    if data in ("zeros", "holes") and name == "median_modes":
        pytest.skip("the order of the steps shows")
    check(lambda: WAYS[name](FLOATS[data], mode))


def test_first_filter_is_not_lost():
    """Where the second of two filters fails, the first one has been at work."""

    def f():
        x, out = X[:90, :90].copy(), np.zeros((90, 90))
        try:
            ndi.gaussian_filter(x, 1, mode=["reflect", "nope"], output=out)
        except RuntimeError as error:
            return out, repr(error)

    check(f)
    turbosci.install()
    assert turbosci.image._waiting.filter is None


def test_large():
    """Sizes at which results go past the caches of any processor."""
    x = np.random.default_rng(3).normal(size=(2100, 2300))
    for f in (lambda: ndi.gaussian_filter(x, 1), lambda: ndi.sobel(x), lambda: ndi.maximum_filter(x, 5), lambda: ndi.median_filter(x, 3), lambda: ndi.zoom(x, 1.1, order=1), lambda: signal.sosfiltfilt(SOS, x), lambda: signal.lfilter([1], [1, 0.5], x), lambda: signal.resample_poly(x, 3, 2, axis=1), lambda: stats.rankdata(x, axis=1)):
        check(f)


def test_irfft2():
    r = np.random.default_rng(15)
    for shape in ((600, 301), (512, 401), (301, 383), (263, 1009), (2, 40_001), (40_001, 2)):
        for kind in ("c16", "c8"):
            x = (r.normal(size=shape) + 1j * r.normal(size=shape)).astype(kind)
            for norm in ("backward", "ortho", "forward"):
                check(lambda: fft.irfft2(x, norm=norm))
                check(lambda: fft.hfftn(np.asfortranarray(x), axes=(1, 0), norm=norm))
                check(lambda: fft.irfftn(x, (shape[0], 2 * shape[1] - 1), norm=norm))


RANKED = {
    "plain": np.random.default_rng(19).normal(size=(130, 140)),
    "ties": np.random.default_rng(20).integers(-5, 6, (130, 140)) * 0.5,
    "zeros": np.where(np.random.default_rng(21).random((130, 140)) < 0.5, 0.0, -0.0),
    "infinite": np.random.default_rng(22).choice([np.inf, -np.inf, 0.0, 1.0, -1.0, 1e-310], (130, 140)),
    "nan": np.where(np.random.default_rng(23).random((130, 140)) < 1e-3, np.nan, RANKED_X := np.random.default_rng(24).normal(size=(130, 140))),
    "single": RANKED_X.astype("f4"),
    "ints": np.random.default_rng(25).integers(-9, 9, (130, 140)),
    "gaps": np.tile(RANKED_X, (2, 2))[::2, ::2],
    "fortran": np.asfortranarray(RANKED_X),
    "constant": np.ones((130, 140)),
}
OPTIONS = [{}, {"method": "asymptotic"}, {"alternative": "less"}, {"alternative": "greater", "method": "asymptotic"}, {"alternative": "Less"}, {"alternative": "no"}, {"nan_policy": "omit"},
           {"keepdims": True}, {"method": "exact"}, {"axis": -1}, {"axis": None}, {"axis": 2}]


@pytest.mark.parametrize("data", RANKED)
def test_rank_tests(data):
    x = RANKED[data]
    y = x[::-1, ::-1] + 0.5
    if data == "infinite":
        y = x[::-1, ::-1]
    with_z = lambda found: (*found, getattr(found, "zstatistic", None))
    for option in OPTIONS:
        given = {"axis": 1, **option}
        check(lambda: with_z(stats.mannwhitneyu(x, y[:, :60], **given)))
        check(lambda: with_z(stats.wilcoxon(x, **given)))
        check(lambda: with_z(stats.wilcoxon(x, y, correction=True, **given)))
        if set(option) <= {"axis", "nan_policy", "keepdims"}:
            check(lambda: tuple(stats.kruskal(x, y[:, :60], **given)))
            check(lambda: tuple(stats.kruskal(x[:, :9], y[:, :60], x[:, 9:], y[:, 60:], **given)))
    check(lambda: with_z(stats.mannwhitneyu(x, y[:60], False)))
    check(lambda: with_z(stats.mannwhitneyu(x[:, :8], y, axis=1)))
    check(lambda: with_z(stats.mannwhitneyu(x, y[0], axis=1)))
    check(lambda: with_z(stats.mannwhitneyu(x, y.tolist(), axis=1)))
    check(lambda: with_z(stats.mannwhitneyu(x, x[:, :0], axis=1)))
    for zeros in ("wilcox", "pratt", "zsplit", "none"):
        check(lambda: with_z(stats.wilcoxon(x, None, zeros)))
    check(lambda: with_z(stats.wilcoxon(x[:50])))
    check(lambda: with_z(stats.wilcoxon(x, y[:, 1:], axis=1)))
    check(lambda: tuple(stats.kruskal(x)))
    check(lambda: tuple(stats.kruskal(x, y, x.T)))
    check(lambda: tuple(stats.kruskal(x, x[:0])))


@pytest.mark.parametrize("workers", [1, 3, 64])
def test_transform_workers(workers, monkeypatch):
    """Lines go to workers of scipy's C code, or to threads of our own."""
    most = min(workers, turbosci.signal._workers())  # scipy has no more of them than that
    monkeypatch.setattr(turbosci.signal, "_workers", lambda: most)
    turbosci.set_threads(24)
    r = np.random.default_rng(16)
    for shape in ((1201, 420), (407, 1009), (47, 6000), (6000, 47)):
        x = r.normal(size=shape)
        for axis in (0, 1):
            check(lambda: (fft.fft(x, axis=axis), fft.ifft(x.astype("c8"), axis=axis), fft.rfft(x, axis=axis), fft.irfft(x + 0j, axis=axis)))
        check(lambda: (fft.fft2(x + 0j), fft.rfft2(x), fft.irfft2(x + 0j, norm="ortho")))


@pytest.mark.parametrize("workers", [1, 3, 24])
@pytest.mark.parametrize("dtype", ["f8", "f4"])
@np.errstate(all="ignore")
def test_there_and_back(dtype, workers, way, monkeypatch):
    """Convolutions and analytic signals a few hundred rows at a time."""
    most = min(workers, turbosci.signal._workers())  # scipy has no more of them than that
    monkeypatch.setattr(turbosci.signal, "_workers", lambda: most)
    turbosci.set_threads(24)
    r = np.random.default_rng(31)
    for shape, small in (((130, 210), (11, 17)), ((37, 901), (37, 40)), ((901, 37), (300, 9)), ((67, 67), (67, 67)), ((5, 3000), (2, 3))):
        x, y = r.normal(size=shape).astype(dtype), r.normal(size=small).astype(dtype)
        holes = x.copy()
        holes[shape[0] // 2, 1] = np.nan
        for given in (x, np.asfortranarray(x), x[::-1], x[:, ::2], holes, np.zeros_like(x)):
            for mode in ("full", "same", "valid"):
                check(lambda: signal.fftconvolve(given, y[:, : given.shape[1]], mode))
            check(lambda: signal.fftconvolve(y, given))
            for axes in (0, 1, -1, [1, 0], [0, 1]):
                check(lambda: signal.fftconvolve(given, given[:, ::-1], axes=axes))
            check(lambda: signal.fftconvolve(given, given[:1], axes=1))
            for n in (None, 1, 2, 50, given.shape[1] + 7):
                check(lambda: signal.hilbert(given, n))
            check(lambda: (fft.irfft(given), fft.irfft(given, axis=1), fft.irfft(given, 64), fft.irfft(given, norm="ortho"), fft.irfft(given, axis=0)))
        check(lambda: signal.fftconvolve(x, y.astype("f4")))
        check(lambda: signal.fftconvolve(x, y * 1j))
        check(lambda: signal.fftconvolve((x * 9).astype(int), (y * 9).astype(int)))
        with fft.set_workers(2):
            check(lambda: (signal.fftconvolve(x, y), signal.hilbert(x), fft.irfft(x)))
    check(lambda: fft.irfft(np.ones((3000, 1))))


def test_convolution_has_its_own_memory():
    turbosci.install()
    x = np.random.default_rng(32).normal(size=(300, 400))
    a = signal.fftconvolve(x, x[:9, :9])
    b = signal.fftconvolve(x, x[:9, :9])
    kept = a.copy()
    assert a.flags.owndata and a.base is None and not np.shares_memory(a, b)
    b[:] = 0
    assert np.array_equal(a, kept)
    # Only the convolution itself needs no copy.
    c = scipy.signal._signaltools.xp_copy(a)
    assert not np.shares_memory(a, c)


def _apart(x):
    """The same numbers with gaps between them."""
    held = np.zeros([2 * n for n in x.shape], x.dtype)
    held[(slice(None, None, 2),) * x.ndim] = x
    return held[(slice(None, None, 2),) * x.ndim]


@pytest.mark.parametrize("dtype", ["f4", "f8", "c8", "c16"])
@np.errstate(all="ignore")
def test_own_fill(dtype, way):
    r = np.random.default_rng(17)
    turbosci.install()
    for shape in ((9001,), (70, 81), (5, 6, 7), (2, 9000), (1, 1)):
        x = np.where(r.random(shape) < 0.1, r.choice(EDGES, shape), r.normal(size=shape)).astype(dtype)
        for given in (x, np.asfortranarray(x), _apart(x), x[::-1]):
            for wanted in (shape, tuple(n + 5 for n in shape), tuple(max(n - 3, 1) for n in shape), (shape[0] + 9000, *shape[1:])):
                expected = np.zeros(wanted, dtype)
                both = tuple(slice(0, min(n, m)) for n, m in zip(shape, wanted))
                expected[both] = given[both]
                assert turbosci._common.filled(wanted, given).tobytes() == expected.tobytes()
            if x.dtype.kind == "f":
                found = turbosci._common.filled(shape, given, np.result_type(x.dtype, "F"))
                assert found.tobytes() == (given + 0j).tobytes()
    assert turbosci._common.filled((3, 3), np.zeros((3, 3), int)) is None
    assert turbosci._common.filled((3, 3), np.zeros((3, 3), ">f8")) is None


@pytest.mark.parametrize("dtype", ["c8", "c16"])
@np.errstate(all="ignore")
def test_own_one_sided(dtype):
    r = np.random.default_rng(18)
    for shape in ((301, 402), (40, 21, 31), (2, 9001), (1, 5), (5, 1)):
        x = (r.choice([*EDGES, 0.3, -7.0], shape) + 1j * r.choice([*EDGES, 0.3, -7.0], shape)).astype(dtype)
        for axis, n in enumerate(shape):
            expected, found = np.moveaxis(x.copy(), axis, -1), x.copy()
            with np.errstate(all="ignore"):
                expected[..., 1 : (n + 1) // 2] *= 2.0
            expected[..., n // 2 + 1 :] = 0.0
            expected = np.ascontiguousarray(np.moveaxis(expected, -1, axis))
            assert turbosci._core.one_sided(found, axis, (n + 1) // 2, n // 2 + 1)
            assert np.array_equal(found, expected, equal_nan=True) and np.array_equal(np.signbit(found.real[found == found]), np.signbit(expected.real[found == found]))


def test_sums_of_a_window():
    from turbosci import segments

    r = np.random.default_rng(28)
    for x in (r.normal(size=1000), r.normal(size=999)[::-3], np.array([1e300, 1.0, -1e300]), np.array([-0.0, -0.0]), np.array([1e308, 1e308]), np.array([np.inf, -np.inf]), np.empty(0), r.normal(size=5) * 1j, r.random(9).astype("f4"), np.arange(5), [1, 2.5], np.ones((2, 3))):
        with np.errstate(all="ignore"):
            found, expected = segments._sum(x), sum(x)
        assert type(found) is type(expected) and np.asarray(found).tobytes() == np.asarray(expected).tobytes()
    assert segments._sum([1, 2], 3) == 6 and segments._sum(np.ones(3), 0.5) == 3.5
    for x in (np.ones(100, bool), np.ones(100), np.arange(100) != 70, np.arange(100) > 0, np.empty(0, bool), [], [1, 0]):
        assert segments._all(x) is all(x)
    with pytest.raises(ValueError):
        segments._all(np.ones((100, 2), bool))


def test_threads_that_end():
    """Each keeps memory for its next task and gives it back in the end."""
    x = np.random.default_rng(29).normal(size=(60, 5000))
    jobs = [lambda: ndi.gaussian_filter1d(x, 2, axis=0), lambda: signal.welch(x, nperseg=512)[1], lambda: ndi.median_filter(x, 3), lambda: fft.rfft(x, axis=0)]
    expected = [job() for job in jobs]
    turbosci.install()
    try:
        for turn in range(6):
            found = [None] * 12

            def work(k):
                found[k] = [job() for job in jobs[k % 4 :] + jobs[: k % 4]]

            workers = [threading.Thread(target=work, args=(k,)) for k in range(len(found))]
            [one.start() for one in workers]
            [one.join() for one in workers]
            for k, made in enumerate(found):
                assert all(a.tobytes() == b.tobytes() for a, b in zip(made, expected[k % 4 :] + expected[: k % 4]))
    finally:
        turbosci.uninstall()


def test_uninstall():
    places = [scipy.fft._duccfft.basic, scipy.signal, scipy.signal._signaltools, scipy.signal._upfirdn, scipy.stats, scipy.special]
    places += [getattr(ndi, name) for name in ("_filters", "_interpolation", "_morphology")]
    places += [getattr(stats, name) for name in ("_stats_py", "_kde", "_correlation", "_mannwhitneyu", "_wilcoxon")]
    places += [distance, KDTree, special._ufuncs, scipy.interpolate.interp1d]
    places += [scipy.interpolate.RegularGridInterpolator, scipy.interpolate.NearestNDInterpolator]
    before = [dict(vars(place)) for place in places]
    turbosci.install()
    turbosci.install()
    changed = sum(any(old[k] is not v for k, v in vars(place).items() if k in old) for old, place in zip(before, places))
    turbosci.uninstall()
    assert changed == len(places) and not turbosci.installed()
    for old, place in zip(before, places):
        now = vars(place)
        assert old.keys() == now.keys() and all(old[k] is now[k] for k in old), place


def splits(monkeypatch, module, f):
    """How many calls inside f were shared out over threads."""
    done, original = [], module.split.pieces

    def pieces(job, ranges):
        found = original(job, ranges)
        done.append(found is not None and len(ranges) > 1)
        return found

    monkeypatch.setattr(module.split, "pieces", pieces)
    f()
    return sum(done)


def owned(monkeypatch, f):
    """How many calls inside f our own image loops did, on all cores."""
    done = []

    def count(function):
        def wrapper(*args):
            found = function(*args)
            done.append(found is not None and found is not False or function in silent)
            return found

        return wrapper

    class Transforms:  # those that scipy's C code shares among workers
        def __getattr__(self, name):
            function = getattr(plain, name)
            return lambda *args: done.append(args[-1] > 1) or function(*args)

    plain = scipy.fft._duccfft.basic.pfft._original
    monkeypatch.setattr(scipy.fft._duccfft.basic.pfft, "_original", Transforms())
    silent = [getattr(turbosci._core, name) for name in ("image_erosion", "density", "distances")]
    for name in dir(turbosci._core):
        if name.startswith(("image_", "line_", "lines_", "fourier")) and name != "image_loops" or name in ("density", "distances", "linear", "straight"):
            monkeypatch.setattr(turbosci._core, name, count(getattr(turbosci._core, name)))
    f()
    return sum(done)


WIDE = np.tile(X, (2, 1))
SPOTS = np.random.default_rng(9).random((70_001, 3))
LEFT = {"map_line", "affine_line", "map_out", "affine_0", "shift_half", "affine_plane", "map_wide", "geometric", "bad_order", "bad_matrix", "bad_spots", "affine_nan", "affine_same", "shift_all"}
FAST = {
    **{f"warp {n}": (lambda n: lambda: WARPS[n](WIDE, "mirror"))(n) for n in WARPS if n not in LEFT},
    "warp map_line": lambda: ndi.map_coordinates(X, _spots(X, (70_000,)), order=1),
    **{f"shape {n}": (lambda n: lambda: SHAPES[n](WIDE, "mirror"))(n) for n in SHAPES if not n.startswith("bad")},
    **{f"binary {n}": (lambda n: lambda: BINARY[n](WIDE > 0, 0))(n) for n in BINARY if n not in ("three", "until_mask", "fill", "distance", "bad_mask", "empty")},
    **{f"pdist {m}": (lambda m: lambda: distance.pdist(P, m))(m) for m in turbosci.METRICS},
    **{f"more {n}": (lambda n: lambda: MORE[n](WIDE, 1))(n) for n in "savgol savgol_wrap resample upfirdn decimate hilbert fftconvolve_axes medfilt2d medfilt2d_wide medfilt mannwhitneyu wilcoxon kruskal".split()},
    "fft fft": lambda: fft.fft(WIDE, axis=0),
    **{f"fft {n}": (lambda n: lambda: getattr(fft, n)(WIDE))(n) for n in "ifft rfft irfft hfft ihfft rfft2 rfftn".split()},
    **{f"fft {n}": (lambda n: lambda: getattr(fft, n)(WIDE + 0j))(n) for n in ("fft2", "fftn")},
    **{f"kde {n}": (lambda n: lambda: KDES[n](SPOTS[:4000].T))(n) for n in ("one", "two", "weights", "log")},
    **{n: (lambda n: lambda: INTERPOLATORS[n](SPOTS))(n) for n in "interp1d grid_3 interpn".split()},
    **{n: (lambda n: lambda: FILTERS[n](X, "reflect"))(n) for n in FILTERS if n != "bad"},
    **{m: (lambda m: lambda: distance.cdist(A, B, m))(m) for m in turbosci.METRICS},
    **{n: (lambda n: lambda: SIGNALS[n](X, 1))(n) for n in SIGNALS if n not in ("lfilter_state", "filtfilt_pad", "rank_flat")},
}


@pytest.mark.parametrize("name", sorted(FAST))
def test_is_split(name, monkeypatch):
    monkeypatch.undo()  # the sizes in use
    turbosci.install()
    assert splits(monkeypatch, turbosci, FAST[name]) >= 1 or owned(monkeypatch, FAST[name]) >= 1


@pytest.mark.parametrize("name", sorted(LEFT - {"geometric", "bad_order", "bad_matrix", "bad_spots", "affine_nan", "affine_same"}))
def test_warp_is_split(name, monkeypatch):
    if name == "affine_line" and ARM:
        pytest.skip("one row is not split, and our loop may round in another way than scipy")
    turbosci.install()
    x = X.reshape(-1)[:240_000].reshape(600, 400)
    f = lambda: WARPS[name](x, "mirror")
    assert splits(monkeypatch, turbosci, f) >= 1 or owned(monkeypatch, f) >= 1


def test_small_is_left(monkeypatch):
    monkeypatch.undo()
    turbosci.install()
    x = X[:200, :200]
    calls = [lambda f=f: f(x, "mirror") for f in (*FILTERS.values(), *SHAPES.values()) if f not in (FILTERS["bad"], SHAPES["bad_origin"], SHAPES["bad_shape"])]
    calls += [lambda: distance.pdist(x[:, :5]), lambda: distance.cdist(x[:, :5], x[:, 5:10]), lambda: fft.fft2(x), lambda: signal.lfilter([1.0], [1.0, 0.1], x)]
    calls += [lambda: _kde(1)(x[0]), lambda: stats.rankdata(x, axis=1), lambda: ndi.zoom(x[:90, :90], 1.1)]
    assert not any(splits(monkeypatch, turbosci, f) for f in calls)


def test_tree_has_workers():
    seen = []

    class Tree(KDTree):
        pass

    def spy(self, x, *args, **kwargs):
        seen.append(kwargs.get("workers"))

    original = KDTree.query, KDTree.query_ball_point
    try:
        KDTree.query = KDTree.query_ball_point = spy
        turbosci.install()
        tree = Tree(SPOTS[:100])
        for f in (tree.query, tree.query_ball_point):
            f(SPOTS, 1)
            f(SPOTS, 1, workers=1)
            f(SPOTS[:9], 1)
        assert seen == [4, 1, None] * 2
    finally:
        turbosci.uninstall()
        KDTree.query, KDTree.query_ball_point = original


def test_methods_of_plain_trees():
    tree, seen = spatial.cKDTree, []

    class Tree(tree):
        def query(self, x, *args, **kwargs):
            seen.append(len(x))
            return super().query(x, *args, **kwargs)

    before = tree.query, tree.query_ball_point
    turbosci.install()
    try:
        assert tree.query is not before[0] and tree.query.__doc__ == before[0].__doc__ and tree.query.__name__ == "query"
        points = np.random.default_rng(81).random((5000, 2))
        for one in (Tree(points), pickle.loads(pickle.dumps(tree(points)))):
            assert isinstance(one, tree)
            found = one.query(points, 2)
            assert [part.tobytes() for part in found] == [part.tobytes() for part in before[0](one, points, 2)]
        assert seen == [5000]
        with pytest.raises(TypeError):
            tree(points).query(points, nobody=2)
    finally:
        turbosci.uninstall()
    assert (tree.query, tree.query_ball_point) == before


def test_special_is_replaced():
    for name, grain in turbosci.SPECIAL.items():
        assert turbosci.special.parallelize(getattr(special, name), grain), name
        assert turbosci.special.restore(getattr(special, name)), name


FEW_THREADS = """
import os, resource, sys, threading
import numpy as np, scipy.fft as fft, scipy.interpolate as interpolate, scipy.ndimage as ndi, scipy.signal as signal, scipy.spatial as spatial, scipy.special as special
import turbosci
turbosci.set_threads(8)
def results():
    x = np.random.default_rng(0).normal(size=(700, 600))
    z, p = x + 1j * x[::-1], x.reshape(-1, 6)
    return [signal.fftconvolve(x, x[:300, :200]), fft.fft2(x), fft.ifft(z, axis=0), fft.rfft(x, axis=0), fft.fft(z.copy(), axis=0, overwrite_x=True),
            signal.hilbert(x), ndi.gaussian_filter(x, 2), ndi.median_filter(x, 3), special.ndtr(x), signal.lfilter([1, 2], [1, 0.5], x),
            spatial.KDTree(p[:3000]).query(p[3000:9000], 3)[0], interpolate.NearestNDInterpolator(p[:3000], p[:3000, 0])(p[3000:9000])]
expected = results()
turbosci.install()
if sys.argv[1] == "fork":
    results()
    child = os.fork()
    if child:
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
else:  # room for less than one more stack; scipy has its own threads by now
    with open("/proc/self/statm") as file:
        used = int(file.read().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (used + (1 << 30) - (1 << 26), -1))
    try:
        threading.Thread(target=int).start()
        sys.exit(77)
    except RuntimeError:
        pass
differ = [k for k, (a, b) in enumerate(zip(expected, results())) if a.tobytes() != b.tobytes()]
if differ:
    print("differ:", differ, file=sys.stderr, flush=True)
os._exit(bool(differ)) if sys.argv[1] == "fork" else sys.exit(bool(differ))
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs its limits")
@pytest.mark.parametrize("way", ["fork", "none"])
def test_without_threads(way):
    """In a process made by fork, and where the system gives no more threads:
    there is no room left for their stacks of 1 GB."""
    import resource

    def limit():
        if way == "none":
            resource.setrlimit(resource.RLIMIT_STACK, (1 << 30, resource.getrlimit(resource.RLIMIT_STACK)[1]))

    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore"}
    done = subprocess.run([sys.executable, "-c", FEW_THREADS, way], env=environment, preexec_fn=limit, capture_output=True, text=True, timeout=120)
    if done.returncode == 77:
        pytest.skip("this system gives threads all the same")
    assert done.returncode == 0, done.stderr[-2000:]

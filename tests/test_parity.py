"""Every accelerated call against scipy itself, bit for bit."""
import warnings

import numpy as np
import pytest
import scipy.ndimage as ndi
import scipy.signal as signal
import scipy.special as special
import scipy.stats as stats
from scipy.spatial import distance

import turbosci

rng = np.random.default_rng(0)
X = rng.normal(size=(403, 601))
HOLES = X.copy()
HOLES[::37, ::41] = np.nan
CUBE = rng.integers(0, 255, (41, 53, 67)).astype(np.uint8)
A, B = rng.random((501, 7)), rng.random((403, 7))
SOS = signal.butter(4, 0.1, output="sos")


@pytest.fixture(autouse=True)
def _clean():
    turbosci.uninstall()
    turbosci.set_threads(4)
    yield
    turbosci.uninstall()
    turbosci.set_threads(0)


def outcome(f):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            result = f()
        except Exception as error:
            return type(error).__name__, str(error)
    return result, sorted({str(w.message) for w in seen})


def check(f):
    turbosci.uninstall()
    expected = outcome(f)
    turbosci.install()
    found = outcome(f)
    assert expected[1] == found[1]
    for x, y in zip(*(r if isinstance(r, tuple) else (r,) for r in (expected[0], found[0])), strict=True):
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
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


def test_uninstall():
    before = ndi._filters._nd_image, distance.cdist, special.seterr
    turbosci.install()
    turbosci.install()
    turbosci.uninstall()
    assert before == (ndi._filters._nd_image, distance.cdist, special.seterr) and not turbosci.installed()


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


FAST = {
    **{n: (lambda n: lambda: FILTERS[n](X, "reflect"))(n) for n in FILTERS if n != "bad"},
    **{m: (lambda m: lambda: distance.cdist(A, B, m))(m) for m in turbosci.METRICS},
    **{n: (lambda n: lambda: SIGNALS[n](X, 1))(n) for n in SIGNALS if n not in ("lfilter_state", "filtfilt_pad", "rank_flat")},
}


@pytest.mark.parametrize("name", sorted(FAST))
def test_is_split(name, monkeypatch):
    turbosci.install()
    assert splits(monkeypatch, turbosci, FAST[name]) >= 1


def test_special_is_replaced():
    for name, grain in turbosci.SPECIAL.items():
        assert turbosci.parallelize(getattr(special, name), grain), name
        assert turbosci.restore(getattr(special, name)), name

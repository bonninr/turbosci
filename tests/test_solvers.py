"""Sparse matrices, graphs, meshes, splines, tests and solvers against scipy."""
import functools

import numpy as np
import pytest
import scipy.fft as fft
import scipy.integrate as integrate
import scipy.interpolate as interpolate
import scipy.optimize as optimize
import scipy.signal as signal
import scipy.sparse as sparse
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as linalg
import scipy.spatial as spatial
import scipy.special as special
import scipy.stats as stats
from test_parity import _clean, check  # noqa: F401

from turbosci.interpolate import UNSTEADY

rng = np.random.default_rng(0)
FORMS = "csr", "csc", "coo"


def parts(a):
    """What a sparse array is made of; other results as they are."""
    if not sparse.issparse(a):
        return a
    arrays = (*a.coords, a.data) if a.format == "coo" else (a.indptr, a.indices, a.data)
    return (type(a).__name__, a.shape, bool(getattr(a, "has_sorted_indices", True)), *(np.asarray(x) for x in arrays))


def random_sparse(n, m, count, form="csr", dtype="f8", twice=False, wide=False):
    r = np.random.default_rng(n + count)
    row, column = r.integers(0, max(n, 1), count), r.integers(0, max(m, 1), count)
    kind = np.int64 if wide else np.int32
    value = r.normal(size=count) * 5
    if count:
        value[::11] = 0
    a = sparse.coo_array((value.astype(dtype), (row.astype(kind), column.astype(kind))), shape=(n, m))
    if not twice:
        a.sum_duplicates()
    return a.asformat(form)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i4", "c16"])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("shape", [(300, 200, 9000), (1, 50, 30), (50, 1, 30), (40, 30, 0), (2000, 2000, 700)])
def test_sparse_products(shape, form, dtype):
    n, m, _ = shape
    a, b = random_sparse(*shape, form, dtype), random_sparse(m, n, shape[2], form, dtype)
    x, y = rng.normal(size=m), rng.normal(size=(m, 3))
    if m > 3:
        x[:3] = np.nan, np.inf, -0.0
    check(lambda: a @ x)
    check(lambda: a @ x[::-1])
    check(lambda: a @ y)
    check(lambda: a @ y.astype("f4"))
    check(lambda: a.T @ np.arange(n))
    check(lambda: parts(a @ b))
    check(lambda: parts(a.multiply(a)))
    check(lambda: parts(a + a.T.T * 2))
    check(lambda: parts(a - a))
    check(lambda: a.toarray())
    check(lambda: a.toarray(order="F"))
    for form in FORMS:
        check(lambda: parts(a.asformat(form)))


@pytest.mark.parametrize("wide", [False, True])
def test_sparse_not_in_order(wide):
    """Numbers at the same place, and rows out of order."""
    a = random_sparse(80, 60, 9000, "coo", twice=True, wide=wide)
    x = rng.normal(size=60)
    check(lambda: a @ x)
    check(lambda: parts(a.tocsr()))
    check(lambda: parts(a.tocsc()))
    r = np.random.default_rng(3)
    start = np.arange(0, 9001, 100)
    b = lambda: sparse.csr_array((r.permutation(9000) * 1.0, np.random.default_rng(1).integers(0, 60, 9000), start), shape=(90, 60))
    for f in (lambda c: c @ x, lambda c: c + c, lambda c: c @ c.T, lambda c: c.sorted_indices(), lambda c: c.toarray(), lambda c: c.tocsc(), lambda c: c.sum(axis=0), lambda c: c[3:7]):

        def run():
            nonlocal r
            r = np.random.default_rng(3)
            return parts(f(b()))

        check(run)


def test_sparse_with_nan():
    a = random_sparse(70, 70, 900)
    a.data[::7] = np.nan
    a.data[1::7] = np.inf
    a.data[2::7] = -0.0
    for f in (lambda: a @ a, lambda: a + a, lambda: a.multiply(a), lambda: a @ np.ones(70), lambda: a.toarray(), lambda: a.tocsc(), lambda: a.max(axis=0)):
        check(lambda: parts(f()))


def test_sparse_shapes_that_do_not_fit():
    a = random_sparse(70, 60, 900)
    check(lambda: a @ np.ones(61))
    check(lambda: a @ a)
    check(lambda: a + a.T)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("k", [1, 5])
def test_svds(form, k):
    a = random_sparse(150, 90, 3000, form)
    check(lambda: linalg.svds(a, k=k, random_state=0))
    check(lambda: linalg.svds(a, k=k, random_state=0, return_singular_vectors=False))


def test_cg():
    n = 40
    line = sparse.diags_array([-np.ones(n - 1), 4.0 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1])
    a = (sparse.kron(sparse.eye_array(n), line) + sparse.kron(line, sparse.eye_array(n))).tocsr()
    b = rng.normal(size=n * n)
    seen = []
    for kwargs in ({}, {"rtol": 1e-10}, {"maxiter": 3}, {"maxiter": 0}, {"atol": 1.0}, {"x0": b / 9}, {"rtol": 10.0}):
        check(lambda: linalg.cg(a, b, **kwargs))
        check(lambda: linalg.cg(a.tocsc(), b, **kwargs))
    check(lambda: linalg.cg(a, np.zeros(n * n)))
    check(lambda: linalg.cg(a, b[:, None]))
    check(lambda: linalg.cg(a, b[:5]))
    check(lambda: linalg.cg(a, np.where(b > 2, np.nan, b), maxiter=5))
    check(lambda: linalg.cg(a, b, callback=lambda x: seen.append(x[0]), maxiter=4))
    assert seen[:4] == seen[4:]


@pytest.mark.parametrize("form", (*FORMS, "lil"))
@pytest.mark.parametrize("n, count", [(500, 300), (500, 5000), (1, 1), (3000, 0), (3000, 3000)])
def test_connected_components(n, count, form):
    a = random_sparse(n, n, count, form)
    for kwargs in ({}, {"directed": False}, {"connection": "strong"}, {"connection": "strong", "directed": False}, {"return_labels": False}):
        check(lambda: csgraph.connected_components(a, **kwargs))
    check(lambda: csgraph.connected_components(random_sparse(5, 6, 9, form)))
    check(lambda: csgraph.connected_components(a, connection="none"))


@pytest.mark.parametrize("n, count", [(400, 300), (400, 5000), (2, 1), (3000, 9000)])
def test_dijkstra(n, count):
    a = abs(random_sparse(n, n, count))
    for kwargs in ({"indices": [0, 1]}, {"indices": 1}, {"indices": [[0, -1], [1, 0]]}, {"indices": [0], "limit": 4}, {"indices": [0], "limit": 0}, {"indices": [n]}, {"indices": [0], "limit": -1}, {"indices": [0, 1], "min_only": True}, {"indices": [0], "directed": False}, {"indices": [1], "return_predecessors": True}):
        for unweighted in (False, True):
            check(lambda: csgraph.dijkstra(a, unweighted=unweighted, **kwargs))
    check(lambda: csgraph.dijkstra(a.astype("i8"), indices=[0]))
    one_way = sparse.csr_array(-np.triu(np.ones((9, 9)), 1))
    check(lambda: csgraph.dijkstra(one_way, indices=[0]))
    if n < 1000:
        check(lambda: csgraph.dijkstra(a))


def points_of(kind, n, d):
    r = np.random.default_rng(n)
    return r.random((n, d)) if kind == "random" else r.integers(0, 6, (n, d)) / 5 if kind == "grid" else np.zeros((n, d))


@pytest.mark.parametrize("d", [1, 2, 3, 6])
@pytest.mark.parametrize("kind", ["random", "grid", "equal"])
@pytest.mark.parametrize("tree", [spatial.cKDTree, spatial.KDTree])
def test_pairs_of_trees(tree, kind, d):
    a, b = (lambda n=n: tree(points_of(kind, n, d), leafsize=5) for n in (400, 90))
    for r in (0.2, 0, 1e9, np.inf, -1.0, [0.1, 0.2, 0.2, 1.0], [1.0, 0.1], [], np.array([0.3]), [[0.1]]):
        check(lambda: a().count_neighbors(b(), r))
        check(lambda: a().count_neighbors(b(), r, cumulative=False))
    check(lambda: a().count_neighbors(a(), 0.2, p=1))
    check(lambda: a().count_neighbors(a(), 0.2, weights=np.arange(400.0)))
    one = b()
    for r in (0.2, 0, 1.0):
        check(lambda: one.query_pairs(r, output_type="ndarray"))
        check(lambda: sorted(one.query_pairs(r)))
        check(lambda: one.query_pairs(r, eps=0.1, output_type="ndarray"))


@pytest.mark.parametrize("d", [2, 3, 4])
@pytest.mark.parametrize("kind", ["random", "grid"])
def test_meshes(kind, d):
    points = np.unique(points_of(kind, 150, d), axis=0)
    places = np.concatenate([rng.random((3000, d)) * 1.4 - 0.2, points, (points[1:] + points[:-1]) / 2])
    places[7] = np.nan
    places[8, 0] = np.inf
    mesh = lambda: spatial.Delaunay(points)
    check(lambda: mesh().transform)
    check(lambda: mesh().find_simplex(places))
    check(lambda: mesh().find_simplex(places.astype("f4")))
    check(lambda: mesh().find_simplex(places[:, None]))
    check(lambda: mesh().find_simplex(places, tol=0.01))
    check(lambda: mesh().find_simplex(places, bruteforce=True))
    check(lambda: mesh().find_simplex(places[:, :1]))
    check(lambda: mesh().find_simplex(places[:0]))
    check(lambda: mesh().find_simplex(places[0]))
    for values in (points[:, 0], points, points + 1j):
        for kwargs in ({}, {"fill_value": 0.5}, {"rescale": True}):
            check(lambda: interpolate.LinearNDInterpolator(points, values, **kwargs)(places))
    check(lambda: interpolate.griddata(points, points[:, 0], tuple(places.T), method="linear"))


@pytest.mark.parametrize("kernel", ["linear", "thin_plate_spline", "cubic", "quintic", "multiquadric", "inverse_multiquadric", "inverse_quadratic", "gaussian"])
def test_radial_functions(kernel):
    if UNSTEADY:
        pytest.skip("scipy does the work, and differs from itself")
    for d, sides in ((1, ()), (2, ()), (2, (3,)), (3, (1,)), (4, ())):
        points, places = rng.random((90, d)) * 3, rng.random((60, d)) * 3
        places[5:9] = places[4]
        values = rng.normal(size=(90, *sides))
        for kwargs in ({"neighbors": 20}, {"neighbors": 90, "smoothing": 0.1}, {"neighbors": 8, "degree": 0}, {"neighbors": 1, "degree": -1}):
            made = lambda: interpolate.RBFInterpolator(points, values, kernel=kernel, epsilon=1.3, **kwargs)
            check(lambda: made()(places))
            check(lambda: made()(places[:0]))
    check(lambda: interpolate.RBFInterpolator(points, values + 1j, kernel=kernel, epsilon=1.3, neighbors=30)(places))
    line = np.linspace(0, 1, 40)[:, None] * [1, 1]  # nothing to be solved
    check(lambda: interpolate.RBFInterpolator(line, line[:, 0], kernel=kernel, epsilon=1.3, neighbors=9, degree=1)(places[:, :2]))


@pytest.mark.parametrize("n", [5, 16, 17, 300, 2000])
def test_smoothing_spline(n):
    x = np.sort(np.random.default_rng(n).random(n)) * 9
    y = np.sin(x) + rng.normal(0, 0.1, n)
    w = rng.random(n) + 0.1
    made = lambda *args, **kwargs: (lambda s: (s.t, s.c, s.k, s.extrapolate, s.axis))(interpolate.make_smoothing_spline(*args, **kwargs))
    for args in ((), (w,)):
        for lam in (None, 0, 1e-3, 2.0, -1.0):
            check(lambda: made(x, y, *args, lam=lam))
    check(lambda: made(x, y[:, None]))
    check(lambda: made(x[::-1], y))
    check(lambda: made(x, y[1:]))
    check(lambda: made(np.round(x), y))
    check(lambda: made(x, np.where(x > 4, np.nan, y)))
    check(lambda: made(x, y, w * 0))
    check(lambda: made(x, np.ones(n)))
    check(lambda: made(x.tolist(), y.tolist()))


@pytest.mark.parametrize("k, df", [(2, 1), (3, 7.5), (5, 40), (12, 300), (3, 100000), (3, np.inf)])
def test_studentized_range(k, df):
    q = np.array([0.0, 1e-3, 0.7, 3.6, 3.6, 9.0, 60.0, np.nan, np.inf, -1.0])
    for name in ("cdf", "sf", "pdf"):
        check(lambda: getattr(stats.studentized_range, name)(q, k, df))
        check(lambda: getattr(stats.studentized_range, name)(3.0, k, df))
        check(lambda: getattr(stats.studentized_range, name)(q[:3, None], [k, 0.5], df))


def test_tukey():
    groups = [rng.normal(k / 4, 1 + k / 5, 30 + k) for k in range(4)]
    for kwargs in ({}, {"equal_var": False}):
        check(lambda: (lambda t: (t.statistic, t.pvalue))(stats.tukey_hsd(*groups, **kwargs)))


@pytest.mark.parametrize("n", [1, 2, 3, 40, 1000])
def test_pearson(n):
    x, y = np.random.default_rng(n).normal(size=(2, n))
    both = np.stack([x, y], axis=1)
    run = lambda *args, **kwargs: (lambda r: (r.statistic, r.pvalue, *(tuple(r.confidence_interval()) if n > 3 else ())))(stats.pearsonr(*args, **kwargs))
    for alternative in ("two-sided", "less", "greater", "other"):
        check(lambda: run(x, y, alternative=alternative))
    for a, b in ((x, x), (x, -x), (x, x * 0 + 1), (x, 1e9 + x * 1e-9), (x * 1e200, y * 1e-200), (x, np.where(y > 0, np.nan, y)), (x, np.where(y > 0, np.inf, y)), (both[:, 0], both[:, 1]), (x, y[1:]), (x.astype("f4"), y), (x.tolist(), y)):
        check(lambda: run(a, b))
    check(lambda: run(x, y, axis=1))


@pytest.mark.parametrize("name, args", [("norm", ()), ("t", (7,)), ("gamma", (2.0,)), ("beta", (2, 5)), ("expon", ()), ("lognorm", (0.9,)), ("weibull_min", (1.7,)), ("chi2", (4,)), ("f", (3, 9)), ("genextreme", (0.1,)), ("gumbel_l", ()), ("halfnorm", ()), ("triang", (0.4,))])
def test_distributions(name, args):
    d = getattr(stats, name)
    x = np.linspace(-3, 12, 5003)
    odd = x.copy()
    odd[::501] = np.resize([np.nan, np.inf, -np.inf, 0.0, 1.0], len(odd[::501]))
    for f in ("pdf", "logpdf", "cdf", "logcdf", "sf", "logsf"):
        for places in (x, odd, odd.astype("f4"), odd[::2], odd[:5000].reshape(50, 100), odd[:0], 2.0):
            check(lambda: getattr(d, f)(places, *args))
            check(lambda: getattr(d(*args, loc=1, scale=2), f)(places))
        check(lambda: getattr(d, f)(x, *args, scale=-1))
        check(lambda: getattr(d, f)(x, *args, scale=np.full(5003, 2.0)))


@pytest.mark.parametrize("name", ["logsumexp", "softmax", "log_softmax"])
def test_sums_of_exponentials(name):
    f = getattr(special, name)
    for shape in ((1,), (9,), (500, 1), (500, 2), (300, 3), (70, 9), (20, 500), (5, 6, 7), (3, 1000)):
        x = rng.normal(size=shape) * 30
        for y in (x, np.asfortranarray(x), np.round(x / 30), x * 0, x.astype("f4"), x[..., ::-1], x * 100, np.round(x).astype(int)):
            for axis in (None, -1, 0, x.ndim - 1, x.ndim):
                check(lambda: f(y, axis=axis))
        for bad in (np.nan, np.inf, -np.inf):
            y = x.copy()
            y.flat[x.size // 2] = bad
            check(lambda: f(y, axis=-1))
            check(lambda: f(np.asfortranarray(y), axis=-1))
    check(lambda: special.logsumexp(x, axis=1, b=x))
    check(lambda: special.logsumexp(x, axis=1, keepdims=True))
    check(lambda: special.logsumexp(x, axis=1, return_sign=True))
    check(lambda: f(x[:, :0], axis=0))
    check(lambda: f(x[:0], axis=1))


@pytest.mark.parametrize("shape", [(8, 8), (90, 90), (33, 61), (61, 33), (1, 9), (0, 3), (9, 130)])
def test_assignment(shape):
    r = np.random.default_rng(shape[0])
    for cost in (r.random(shape), r.integers(0, 4, shape), r.integers(-9, 9, shape) * 0.5, np.zeros(shape), r.random(shape).astype("f4"), r.random(shape)[::-1, ::-1], np.asfortranarray(r.random(shape)), r.random(shape) > 0.5):
        for maximize in (False, True):
            check(lambda: optimize.linear_sum_assignment(cost, maximize))
            check(lambda: optimize.linear_sum_assignment(cost, maximize=maximize))
    for bad in (np.nan, np.inf, -np.inf):
        cost = r.random(shape)
        cost[:, 1:4] = bad
        check(lambda: optimize.linear_sum_assignment(cost))
    check(lambda: optimize.linear_sum_assignment(np.arange(4)))


def test_minimizers():
    x0 = np.array([1.3, 0.7, 0.8, 1.9, 1.2])
    for x in (x0, x0[::2], np.arange(40) / 7, x0[:1], x0.astype("f4"), x0.reshape(5, 1), [1, 2, 3], np.array([np.nan, 1.0]), np.full(3, 1e200)):
        check(lambda: optimize.rosen(x))
    for method in ("Nelder-Mead", "BFGS", "Powell"):
        check(lambda: optimize.minimize(optimize.rosen, x0, method=method).x)


@pytest.mark.parametrize("kwargs", [{}, {"strategy": "rand1exp"}, {"updating": "deferred"}, {"popsize": 5, "mutation": 0.7}, {"init": "random"}, {"polish": False, "recombination": 0.2}])
@pytest.mark.parametrize("n", [1, 2, 7])
def test_differential_evolution(n, kwargs):
    calls = []

    def f(x):
        calls.append(x.tobytes())
        return float(np.sum((x - 0.3) ** 2) - np.cos(3 * x).sum())

    for seed in ({"seed": 1}, {"rng": np.random.default_rng(1)}):

        def run():
            calls.clear()
            given = {name: np.random.default_rng(1) if name == "rng" else value for name, value in seed.items()}
            found = optimize.differential_evolution(f, [(-2, 3)] * n, maxiter=12, **given, **kwargs)
            return found.x, found.fun, found.nfev, found.message, hash(tuple(calls))

        check(run)


@pytest.mark.parametrize("name", ["dctn", "idctn", "dstn", "idstn"])
def test_cosines(name):
    f = getattr(fft, name)
    for shape, axes in (((64, 48), None), ((9, 7, 8, 8), (2, 3)), ((500, 3), (1,)), ((700,), None), ((31, 37), (0, 0))):
        x = rng.normal(size=shape)
        for kind in (1, 2, 3, 4, 5):
            for kwargs in ({}, {"norm": "ortho"}, {"workers": 2}, {"overwrite_x": True}):
                check(lambda: f(x.copy(), kind, axes=axes, **kwargs))
                check(lambda: f(x.astype("f4"), kind, axes=axes, **kwargs))
    check(lambda: f(x + 1j))
    check(lambda: f(x, s=(20, 60)))


@pytest.mark.parametrize("dtype", ["f8", "f4", "c16", "c8", "i4"])
def test_filter_without_feedback(dtype):
    x = (rng.normal(size=9001) * 50).astype(dtype)
    odd = x.copy()
    if dtype != "i4":
        odd[::500] = np.nan
    for taps in (1, 2, 11, 12, 129, 1500):
        b = rng.normal(size=taps)
        for a in (1, 1.0, [2.0], np.array([0.5]), [0.0]):
            for y in (x, odd, x[::-3], x[:300]):
                check(lambda: signal.lfilter(b, a, y))
        check(lambda: signal.lfilter(b.astype("f4"), 1, x))
        check(lambda: signal.lfilter(b.astype("f4"), 1, x.astype("f4")))
        check(lambda: signal.lfilter(b.astype("f4"), np.array([2], "i1"), x.astype("f4")))
        check(lambda: signal.lfilter(b + 1j, 1, x, axis=0))
        check(lambda: signal.lfilter(b, 1, (x * 50).astype("i8")))
        check(lambda: signal.lfilter((b * 9).astype("i4"), 2, x))
        check(lambda: signal.lfilter((b * 9).astype("i4"), 1, (x * 50).astype("i4")))


def test_filters_without_feedback_are_taken():
    """Results alone do not tell which of the two did the work."""
    from turbosci.signal import _straight, steady_products

    b, x = rng.normal(size=33), rng.normal(size=9_000)
    for a in (1, 1.0, [2.0], np.array([2], "i4")):
        for y in (x, x + 1j, x.astype("f4"), (x * 50).astype("i8")):
            assert (_straight(b, a, y) is not None) == steady_products()
    assert _straight(b.astype("i8"), 1, (x * 50).astype("i8")) is None
    assert _straight(b, 0, x) is None


def test_lombscargle():
    x, y, w = np.sort(rng.random(230)) * 40, rng.normal(size=230), rng.random(230)
    freqs = np.linspace(0.05, 9, 777)
    for normalize in (False, True, "power", "normalize", "amplitude", "other"):
        for kwargs in ({}, {"weights": w}, {"floating_mean": True}, {"weights": w, "floating_mean": True}):
            check(lambda: signal.lombscargle(x, y, freqs, normalize=normalize, **kwargs))
    check(lambda: signal.lombscargle(x, y, freqs, True))
    check(lambda: signal.lombscargle(x, y, freqs[:1]))
    check(lambda: signal.lombscargle(x, y[1:], freqs))
    check(lambda: signal.lombscargle(x, y, freqs, weights=-w))
    check(lambda: signal.lombscargle(x, y * 0, freqs, normalize=True))
    check(lambda: signal.lombscargle(np.where(x > 20, np.nan, x), y, freqs))
    check(lambda: signal.lombscargle(x * 0, y, freqs))


def test_turned_volume():
    """Splines of double precision with results of single precision."""
    from scipy import ndimage

    x = rng.normal(size=(9, 40, 50)).astype("f4")
    for order, axes, mode in ((3, (1, 2), "constant"), (3, (0, 2), "nearest"), (1, (1, 2), "mirror"), (2, (1, 2), "constant")):
        check(lambda: ndimage.rotate(x, 15, axes=axes, reshape=False, order=order, mode=mode))
    check(lambda: ndimage.zoom(x, 1.3, order=3))
    check(lambda: ndimage.shift(x, 0.3, order=3))


@pytest.mark.parametrize("name", ["kruskal", "f_oneway", "linregress"])
def test_lines_of_numbers(name):
    f = getattr(stats, name)
    fields = lambda r: (*(tuple(r) if name != "linregress" else tuple(r)), getattr(r, "intercept_stderr", None))
    for n in (1, 2, 3, 40):
        x, y, z = np.random.default_rng(n).normal(size=(3, n))
        more = () if name == "linregress" else (z,)
        for args in ((x, y, *more), (x, x, *more), (x, y * 0, *more), (x * 0, y * 0), (x, np.where(y > 0, np.nan, y), *more), (x, np.where(y > 0, np.inf, y), *more), (x, y[1:], *more), (x.astype("f4"), y, *more), (x[::-1], y[::-1]), (x.tolist(), y), (x[:0], y)):
            check(lambda: fields(f(*args)))
        check(lambda: fields(f(x, y, nan_policy="omit")))
        check(lambda: fields(f(x[:, None], y[:, None], axis=0)))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 18, 700, 701, 50_001, 90_002])
def test_simpson(n):
    x, y = np.cumsum(rng.random(n)), rng.normal(size=n)
    for places in (x, x * 0, np.round(x), x[::-1], None):
        check(lambda: integrate.simpson(y, x=places))
        check(lambda: integrate.simpson(y, x=places, dx=0.1))
        check(lambda: integrate.simpson(np.where(y > 2, np.nan, y), x=places))
        check(lambda: integrate.simpson(y * 1e308, x=places))
    check(lambda: integrate.simpson(y[::2], x=x[::2]))
    check(lambda: integrate.simpson(y.astype("f4"), x=x))
    check(lambda: integrate.simpson(y[None] + [[1.0], [2.0]], x=x))


def test_threads_that_are_refused(monkeypatch):
    import turbosci

    a = random_sparse(300, 300, 9000)
    x = rng.normal(size=300)
    for count in (1, 2, 3, 24):
        turbosci.set_threads(count)
        check(lambda: a @ x)
        check(lambda: parts(a @ a))
        check(functools.partial(stats.studentized_range.cdf, [1.0, 2.0, 3.0], 3, 20))

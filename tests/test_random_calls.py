"""Random calls: result, error and warnings as from scipy. Inputs differ in type,
shape and order in memory, and hold NaN, infinite numbers and zeros of both signs."""
import warnings

import numpy as np
import pytest
import scipy.cluster.hierarchy as ch
import scipy.fft as sf
import scipy.integrate as si
import scipy.interpolate as sip
import scipy.ndimage as nd
import scipy.optimize as so
import scipy.signal as ss
import scipy.spatial as sp
import scipy.spatial.distance as sd
import scipy.special as sc
import scipy.stats as st

import turbosci

R = np.random.default_rng(0)


def pick(*a): return a[int(R.integers(len(a)))]
def num(a, b): return int(R.integers(a, b + 1))
def arr(shape, kinds="ddddfiBl?hF", special=.25):
    n = int(np.prod(shape)); k = pick(*kinds)
    if k in "df":
        x = R.normal(size=n) * pick(1, 1, 1, 50, 1e-3, 1e6)
        if R.random() < .25: x = np.round(x)
        if R.random() < special and n: x[R.integers(0, n, max(1, n // 40))] = pick(np.nan, np.inf, -np.inf, 0., -0., 1e300, 5e-324)
    elif k in "FD": x = R.normal(size=n) + 1j * R.normal(size=n)
    elif k == "?": x = R.random(n) < .5
    else: x = R.integers(0 if k == "B" else -90, 90, n)
    with np.errstate(all="ignore"): x = x.astype(k).reshape(shape)
    m = R.random()
    if m < .1: x = np.asfortranarray(x)
    elif m < .2 and x.ndim: x = np.repeat(x, 2, axis=-1)[..., ::2]
    elif m < .25 and x.ndim: x = x[::-1]
    elif m < .3: x = x.astype(x.dtype.newbyteorder())
    elif m < .33: x = x.tolist() if n < 5000 else x
    return x
def size(): return pick(1, 2, 3, 7, 20, 64, 100, 257, 1000, 4096, 5000)
def im(): return pick((num(1, 9), num(1, 9)), (num(20, 90), num(20, 90)), (num(100, 500), num(100, 500)), (num(2, 30), num(2, 40), num(2, 40)), (size(),), (num(300, 700), 3))
def sig():
    n = size(); return pick((n,), (num(1, 12), n), (n, num(1, 12)), (num(1, 5), num(1, 5), min(n, 2000)))
def ax(x): return num(-np.ndim(x), np.ndim(x) - 1)
def mode(): return pick("reflect", "constant", "nearest", "mirror", "wrap")
C = {}
def case(f): C[f.__name__] = f; return f
def on(mod, name, *a, **k): return lambda: getattr(mod, name)(*a, **k)
@case
def special():
    name = pick(*sorted(turbosci.SPECIAL)); f = getattr(sc, name); s = pick((size(),), im())
    xs = [arr(s if R.random() < .8 else (1,), "dddddfil") if R.random() < .85 else pick(.5, 2, -1., 0, 3.7) for _ in range(getattr(f, "nin", 1))]
    return on(sc, name, *xs)
@case
def gauss(): x = arr(im()); return on(nd, "gaussian_filter", x, pick(1, .5, 2.3, 0, 5), order=pick(0, 0, 1, 2), mode=mode(), truncate=pick(4., 2.))
@case
def gauss1(): x = arr(im()); return on(nd, "gaussian_filter1d", x, pick(1, .5, 2.3, 9), axis=ax(x), mode=mode())
@case
def uniform(): x = arr(im()); return on(nd, "uniform_filter", x, pick(1, 2, 3, 5, 8), mode=mode(), origin=pick(0, 0, 0, -1))
@case
def ranked():
    x = arr(im()); f = pick("median_filter", "minimum_filter", "maximum_filter", "percentile_filter", "rank_filter")
    k = dict(size=pick(2, 3, 5), mode=mode())
    if f == "percentile_filter": k["percentile"] = pick(10, 50, 90, -20)
    if f == "rank_filter": k["rank"] = pick(0, 1, -1)
    if R.random() < .3: k.pop("size"); k["footprint"] = R.random((3,) * np.ndim(x)) < .7
    return on(nd, f, x, **k)
@case
def conv(): x = arr(im()); w = arr((pick(1, 2, 3, 5),) * np.ndim(x), "ddfi", 0); return on(nd, pick("convolve", "correlate"), x, w, mode=mode(), cval=pick(0., 1.5))
@case
def conv1(): x = arr(im()); return on(nd, pick("convolve1d", "correlate1d"), x, arr((num(1, 9),), "ddf", 0), axis=ax(x), mode=mode())
@case
def edges(): x = arr(im()); return on(nd, pick("sobel", "prewitt", "laplace"), x, mode=mode())
@case
def warp():
    x = arr(im(), "ddffiB"); o = num(0, 5); d = np.ndim(x)
    k = dict(order=o, mode=pick("reflect", "constant", "nearest", "mirror", "wrap", "grid-wrap", "grid-constant"), cval=pick(0., 2.), prefilter=pick(True, True, False))
    f = pick("zoom", "shift", "rotate", "affine_transform", "map_coordinates", "spline_filter")
    if f == "zoom": return on(nd, f, x, pick(.5, 1.5, 2, 1), **k)
    if f == "shift": return on(nd, f, x, pick(.5, 1, -2.3), **k)
    if f == "rotate": return on(nd, f, x, pick(30, 90, -12.5), reshape=pick(True, False), **k)
    if f == "affine_transform": return on(nd, f, x, np.eye(d) * pick(1, .8) + R.normal(size=(d, d)) * .05, offset=pick(0, 1.5), **k)
    if f == "map_coordinates": return on(nd, f, x, R.uniform(-3, 40, (d, size())), **k)
    return on(nd, f, x, order=max(o, 2))
@case
def binary():
    x = arr(im(), "??Bi", 0); d = np.ndim(x); f = pick("binary_erosion", "binary_dilation", "binary_opening", "binary_closing", "binary_fill_holes", "distance_transform_edt", "distance_transform_cdt", "label", "find_objects", "grey_erosion", "grey_dilation")
    if f in ("grey_erosion", "grey_dilation"): return on(nd, f, x, size=(3,) * d)
    if f == "find_objects": return on(nd, f, np.abs(np.asarray(arr(im(), "i"))) % 9)
    if f == "distance_transform_edt": return on(nd, f, x, sampling=pick(None, None, .7), return_indices=pick(False, False, True))
    if f.startswith("binary") and f != "binary_fill_holes": return on(nd, f, x, iterations=pick(1, 1, 2), structure=pick(None, np.ones((3,) * d)))
    if f == "label": return on(nd, f, x, structure=pick(None, np.ones((3,) * d)))
    return on(nd, f, x)
@case
def regions():
    s = im(); x = arr(s); l = R.integers(0, pick(2, 9, 300), s); f = pick("sum", "mean", "variance", "standard_deviation", "minimum", "maximum", "median", "center_of_mass", "extrema", "maximum_position")
    return on(nd, f, x, l, pick(None, np.arange(1, 6), 3, np.array([5, 1, 400])))
M = sorted(turbosci.METRICS)
@case
def cdist():
    d = num(1, 9); m = pick(*M, "minkowski", "euclidean", "sqeuclidean", "cosine", "cityblock"); a, b = arr((num(1, 300), d), "dddfi?"), arr((num(1, 300), d), "dddfi?")
    return on(sd, "cdist", a, b, m, **({"p": pick(1, 1.5, 3)} if m == "minkowski" else {}))
@case
def pdist(): return on(sd, "pdist", arr((num(1, 300), num(1, 9)), "dddfi?"), pick(*M, "euclidean", "cosine"))
@case
def tree():
    d = num(1, 5); x = np.asarray(arr((num(1, 3000), d), "dddi", 0), float); q = np.asarray(arr((num(1, 2000), d), "dddi", pick(0, 0, .3)), float)
    if R.random() < .3: x = np.repeat(x, 3, axis=0)
    way = pick("query", "query", "ball", "count", "pairs", "ball_tree"); k = pick(1, 1, 2, 5, [2], 4000); r = pick(.1, .5, 2.); p = pick(2, 2, 1, np.inf, 3.)
    bound = pick(np.inf, np.inf, .5)
    def f():
        t = pick_tree(x)
        if way == "query": return t.query(q, k, p=p, distance_upper_bound=bound)
        if way == "ball": return t.query_ball_point(q, r, p=p, return_sorted=True)
        if way == "count": return t.query_ball_point(q, r, p=p, return_length=True)
        if way == "pairs": return t.query_pairs(min(r, .5), p=p, output_type="set") if len(x) < 1000 else 0
        return t.count_neighbors(sp.KDTree(q), r, p=p) if np.isfinite(q).all() else 0
    pick_tree = pick(sp.KDTree, sp.KDTree, sp.cKDTree); return f
@case
def lines():
    x = arr(sig(), "dddfiFh"); a = ax(x); n = pick(1, 2, 4, 7); f = pick("lfilter", "filtfilt", "sosfilt", "sosfiltfilt", "lfiltic"); w = pick(.1, .3, .7)
    if f == "lfiltic": return lambda: ss.lfilter([1.], [1., -.9], x, axis=a, zi=None)
    if f.startswith("sos"): return on(ss, f, ss.butter(n, w, output="sos"), x, axis=a)
    b, c = ss.butter(n, w) if R.random() < .7 else (ss.firwin(num(2, 90), w), 1.)
    return on(ss, f, b, c, x, axis=a)
@case
def state():
    x = arr(sig(), "dddf"); a = ax(x); b, c = ss.butter(pick(1, 2, 5), .2); z = ss.lfilter_zi(b, c)
    s = list(np.shape(x)); s[a] = len(z); return on(ss, "lfilter", b, c, x, axis=a, zi=np.broadcast_to(z.reshape([-1 if i == a % np.ndim(x) else 1 for i in range(np.ndim(x))]), s).copy())
@case
def resample():
    x = arr(sig(), "dddfiF"); a = ax(x); f = pick("resample_poly", "upfirdn", "resample", "decimate", "savgol_filter", "detrend")
    if f == "resample_poly": return on(ss, f, x, num(1, 7), num(1, 7), axis=a, padtype=pick("constant", "constant", "line"))
    if f == "upfirdn": return on(ss, f, R.normal(size=num(1, 60)), x, num(1, 5), num(1, 5), axis=a, mode="constant" if np.shape(x)[a] < 2 else pick("constant", "constant", "wrap", "reflect"))
    if f == "resample": return on(ss, f, x, num(1, 900), axis=a)
    if f == "decimate": return on(ss, f, x, num(2, 6), axis=a, ftype=pick("iir", "fir"))
    if f == "savgol_filter": return on(ss, f, x, pick(3, 5, 11), 2, axis=a, mode=pick("interp", "mirror", "wrap", "nearest"), deriv=pick(0, 0, 1))
    return on(ss, f, x, axis=a, type=pick("linear", "constant"))
@case
def medfilt(): x = arr(im(), "dddfiB"); return on(ss, "medfilt2d" if np.ndim(x) == 2 and R.random() < .6 else "medfilt", x, pick(3, 5, 7))
@case
def fftconv():
    x = arr(sig(), "dddfF"); y = arr(sig(), "dddfF"); f = pick("fftconvolve", "oaconvolve", "convolve", "correlate"); m = pick("full", "same", "valid")
    if np.size(x) * np.size(y) > 1 << 26: f = "fftconvolve"
    return on(ss, f, x, y, m)
@case
def analytic(): x = arr(sig(), "dddf"); return on(ss, "hilbert", x, axis=ax(x), **({"N": num(1, 3000)} if R.random() < .3 else {}))
@case
def spectra():
    x = arr(sig(), "dddfF"); a = ax(x); f = pick("welch", "periodogram", "spectrogram", "stft", "csd", "coherence"); k = dict(fs=pick(1., 100.), axis=a)
    if f != "periodogram": k["nperseg"] = pick(8, 64, 100, 256)
    if f != "coherence" and f != "stft": k["scaling"] = pick("density", "spectrum")
    if f in ("welch", "periodogram"): k["detrend"] = pick("constant", "linear", False)
    return on(ss, f, *((x, x) if f in ("csd", "coherence") else (x,)), **k)
@case
def fft():
    x = arr(pick(sig(), im()), "dddfFDi"); f = pick("fft", "ifft", "rfft", "irfft", "hfft", "ihfft", "dct", "idct", "dst"); k = dict(axis=ax(x), norm=pick(None, None, "ortho", "forward"), workers=pick(None, None, 2))
    if R.random() < .3: k["n"] = num(1, 3000)
    if f in ("dct", "idct", "dst"): k["type"] = num(1, 4)
    return on(sf, f, x, **k)
@case
def fftn():
    x = arr(im(), "dddfFD"); f = pick("fft2", "rfft2", "irfft2", "fftn", "ifftn", "rfftn", "irfftn", "dctn")
    return on(sf, f, x, norm=pick(None, "ortho"), **({"s": (num(1, 200), num(1, 200))} if R.random() < .3 and np.ndim(x) >= 2 and f[-1] == "2" else {}))
@case
def peaks(): x = arr((size(),), "dddfi"); k = {n: v for n, v in dict(height=0, distance=pick(1, 2, 20), prominence=.5, width=1).items() if R.random() < .4}; return on(ss, "find_peaks", x, **k)
@case
def ranks(): x = arr(pick(sig(), im()), "dddfi?"); return on(st, "rankdata", x, method=pick("average", "min", "max", "dense", "ordinal"), axis=pick(None, ax(x)), nan_policy=pick("propagate", "omit"))
@case
def rank_tests():
    n = num(2, 60); rows = pick((), (num(1, 60),), (num(1, 9), 3)); x, y = arr(rows + (n,), "dddfi", .1), arr(rows + (n if R.random() < .5 else num(2, 60),), "dddfi", .1)
    f = pick("mannwhitneyu", "kruskal", "wilcoxon", "ks_2samp", "ttest_ind", "ttest_rel", "spearmanr", "pearsonr", "brunnermunzel", "friedmanchisquare", "ansari", "levene")
    k = {} if f in ("spearmanr",) else {"axis": -1}
    if f == "friedmanchisquare": return on(st, f, x, x, y, **k)
    return on(st, f, x, y, **k)
@case
def moments():
    x = arr(pick(sig(), im()), "dddfi"); f = pick("skew", "kurtosis", "zscore", "describe", "gmean", "hmean", "sem", "iqr", "trim_mean", "mode", "variation", "median_abs_deviation", "normaltest", "jarque_bera", "moment")
    k = dict(axis=pick(ax(x), ax(x), None)); a = (.1,) if f == "trim_mean" else ()
    if f in ("skew", "kurtosis", "zscore", "describe", "sem", "variation", "mode") and R.random() < .4: k["nan_policy"] = "omit"
    return on(st, f, x, *a, **k)
@case
def boot():
    x = arr((num(2, 300),), "dddf", 0); s = num(0, 99); stat = pick(np.mean, np.median, np.std); b = pick(None, 50); m = pick("percentile", "BCa", "basic")
    return lambda: st.bootstrap((x,), stat, n_resamples=pick_n, batch=b, method=m, rng=np.random.default_rng(s)).confidence_interval
pick_n = 199
@case
def kde():
    d = num(1, 3); x = R.normal(size=(d, num(5, 500))); q = np.asarray(arr((d, num(1, 900)), "ddf", 0), float) * pick(1, 1, 30); f = pick("evaluate", "logpdf", "pdf"); w = pick(None, R.random(x.shape[1])); b = pick(None, "silverman", .3)
    return lambda: getattr(st.gaussian_kde(x, b, w), f)(q)
@case
def inter():
    f = pick("interp1d", "interp1d", "Nearest", "Linear", "Grid", "Pchip", "Spline", "Akima", "make", "griddata"); n = num(4, 400); x = np.sort(R.normal(size=n)); q = np.asarray(arr(pick((size(),), (num(1, 60), num(1, 60))), "dddf", .1), float)
    y = arr((n,) + pick((), (), (3,)), "dddfi", .1)
    if f == "interp1d": kind = pick("linear", "linear", "nearest", "previous", "next", "cubic", "quadratic", "zero"); fill = pick("extrapolate", np.nan, 0.); return lambda: sip.interp1d(x, y, kind, axis=0, bounds_error=False, fill_value=fill, assume_sorted=True)(q)
    if f in ("Pchip", "Akima", "Spline", "make"):
        g = {"Pchip": sip.PchipInterpolator, "Akima": sip.Akima1DInterpolator, "Spline": sip.CubicSpline, "make": sip.make_interp_spline}[f]; nu = pick(0, 0, 1); return lambda: g(x, y)(q, nu)
    d = num(1, 3); p = R.normal(size=(num(8, 300), d)); v = R.normal(size=len(p)); qs = np.asarray(arr((num(1, 3000), d), "ddf", .1), float)
    if f == "Nearest": return lambda: sip.NearestNDInterpolator(p, v)(qs)
    if f in ("Linear", "griddata") and d > 1: return (lambda: sip.LinearNDInterpolator(p, v)(qs)) if f == "Linear" else (lambda: sip.griddata(p, v, qs, method=g_kind))
    axes = [np.sort(R.normal(size=num(2, 20))) for _ in range(d)]; v = arr(tuple(map(len, axes)), "ddf", .1); m = pick("linear", "linear", "nearest", "slinear"); fill = pick(None, np.nan, 0.)
    return lambda: sip.RegularGridInterpolator(axes, np.asarray(v), method=m, bounds_error=False, fill_value=fill)(qs)
g_kind = "linear"
@case
def ode():
    a, b, c = R.normal(size=3); y0 = R.normal(size=num(1, 4)); m = pick("RK45", "RK45", "RK23", "DOP853", "LSODA", "BDF", "Radau"); T = pick(1., 5., -2.); k = {}
    if R.random() < .4: k["t_eval"] = np.linspace(0, T, num(2, 50))
    if R.random() < .3: k["dense_output"] = True
    if R.random() < .3: k["rtol"], k["atol"] = 1e-6, pick(1e-9, 1e-8 * np.ones(len(y0)))
    if R.random() < .3: k["max_step"] = .1
    if R.random() < .2: k["events"] = lambda t, y: y[0] - .1
    f = pick(lambda t, y: a * y + b * np.sin(c * t), lambda t, y: [a * v - v**3 * abs(b) for v in y], lambda t, y: -abs(a) * y * y[::-1])
    def run():
        left = [5_000]
        def g(t, y):  # some of them never end
            left[0] -= 1
            if left[0] < 0: raise ValueError("enough")
            return f(t, y)
        r = si.solve_ivp(g, (0, T), y0, method=m, **k); return r.t, r.y, r.status, r.message, r.nfev, r.njev, r.nlu, r.t_events, r.y_events, r.sol(np.linspace(0, T / 9, 7)) if r.sol else None
    return run
@case
def fit():
    n = num(5, 900); x = np.linspace(0, 4, n); y = 2.5 * np.exp(-1.3 * x) + .5 + .1 * R.normal(size=n); way = pick("curve", "curve", "least", "leastsq", "min")
    s = pick(None, .1 * np.ones(n)); b = pick((-np.inf, np.inf), (0, [3., 3., 3.])); m = pick("trf", "dogbox", "lm"); loss = pick("linear", "soft_l1", "huber"); jac = pick("2-point", "3-point")
    f = lambda x, a, b, c: a * np.exp(-b * x) + c
    g = lambda p: f(x, *p) - y
    if way == "curve": return lambda: so.curve_fit(f, x, y, p0=pick_p, sigma=s, bounds=b)
    if way == "least": return lambda: (lambda r: (r.x, r.cost, r.fun, r.jac, r.grad, r.nfev, r.status, r.message))(so.least_squares(g, pick_p, jac=jac, method=m, loss=loss if m != "lm" else "linear"))
    if way == "leastsq": return lambda: so.leastsq(g, pick_p, full_output=True)
    return lambda: (lambda r: (r.x, r.fun, r.nfev, r.message))(so.minimize(lambda p: float((g(p) ** 2).sum()), pick_p, method=mm))
pick_p = [1., 1., 1.]; mm = "BFGS"
@case
def cluster():
    x = arr((num(2, 260), num(1, 5)), "dddf", 0); m = pick("single", "complete", "average", "weighted", "centroid", "median", "ward"); t = pick(.5, 1., 3)
    def f(): z = ch.linkage(x, m); return z, ch.fcluster(z, t, pick_c), ch.cophenet(z), ch.leaves_list(z)
    return f
pick_c = "distance"
def flat(x, out):
    if isinstance(x, (np.ndarray, np.generic)):
        if x.dtype == object: out.append(("obj", x.shape)); [flat(v, out) for v in x.ravel()]
        else: out.append((type(x).__name__, x.dtype.str, x.shape, x)) 
    elif isinstance(x, (list, tuple)): out.append((type(x).__name__, len(x))); [flat(v, out) for v in x]
    elif isinstance(x, set): out.append(("set", sorted(x)))
    elif x is None or isinstance(x, (int, float, str, slice, bool)): out.append((type(x).__name__, repr(x)))
    elif hasattr(x, "__dict__") and vars(x): out.append(type(x).__name__); [flat(v, out) for v in vars(x).values()]
    else: out.append(type(x).__name__)
    return out
def run(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r = flat(f(), [])
        except Exception as e: r = [("error", type(e).__name__, str(e))]
    return r, sorted({(m.category.__name__, str(m.message)) for m in w})
def bits(x): return np.where(np.isnan(x), np.nan, x).tobytes() if x.dtype.kind in "fc" else x.tobytes()
def differ(a, b):
    if a[1] != b[1]: return f"warnings {a[1]} | {b[1]}"
    a, b = a[0], b[0]
    if len(a) != len(b): return f"parts {str(a[:3])[:200]} | {str(b[:3])[:200]}"
    for i, (x, y) in enumerate(zip(a, b)):
        if len(x) == 4 and isinstance(x[3], (np.ndarray, np.generic)):
            if x[:3] != y[:3]: return f"part {i}: {x[:3]} | {y[:3]}"
            if bits(x[3]) != bits(y[3]):
                u, v = np.atleast_1d(x[3]), np.atleast_1d(y[3]); bad = ~((u == v) | ((u != u) & (v != v)))
                if not bad.any(): return f"part {i}: sign of zero, {x[1:3]}"
                with np.errstate(all="ignore"): return f"part {i}: {x[1:3]} {bad.sum()} differ, first {np.argwhere(bad)[0]}: {u[bad][0]!r} | {v[bad][0]!r}, largest relative {np.nanmax(np.abs(u[bad] - v[bad]) / np.abs(u[bad])):.3g}"
        elif x != y: return f"part {i}: {str(x)[:150]} | {str(y)[:150]}"


@pytest.mark.parametrize("seed", range(16))
def test_random_calls(seed):
    global R
    R = np.random.default_rng(seed)
    for _ in range(120):
        name = pick(*C)
        f = C[name]()
        turbosci.uninstall()
        want = run(f)
        turbosci.install()
        try:
            found = run(f)
        finally:
            turbosci.uninstall()
        if (say := differ(want, found)) and not differ(want, run(f)):  # a few of scipy's own results vary
            values = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__ or ())))
            raise AssertionError(f"{name}: {say}\n{values}")

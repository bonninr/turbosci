"""scipy as it is against turbosci, engines taking turns. Args: [rounds [part of a name ...]]"""
import statistics
import sys
import time

import numpy as np
import scipy
import scipy.fft as fft
import scipy.interpolate as interpolate
import scipy.ndimage as ndi
import scipy.signal as signal
import scipy.special as special
import scipy.stats as stats
from scipy.spatial import KDTree, distance

import turbosci

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rng = np.random.default_rng(0)
x, y = rng.random(1_000_000) + 0.1, rng.random(1_000_000) + 0.1
m = rng.random((1500, 1500))
a, b = rng.random((3000, 16)), rng.random((2000, 16))
sos = signal.butter(4, 0.1, output="sos")
spots = rng.random((2, 1_000_000)) * 1500
ragged = ndi.generate_binary_structure(2, 1)
tree, near = KDTree(rng.random((100_000, 3))), rng.random((100_000, 3))
kde = [stats.gaussian_kde(rng.normal(size=(d, 1000))) for d in (1, 2)]
line = np.linspace(0, 1, 100)
cube = rng.random((100, 100, 100))
grid = interpolate.RegularGridInterpolator((line,) * 3, cube)
nearest = interpolate.NearestNDInterpolator(near[:20_000, :2], near[:20_000, 2])

cases = {n: (lambda f: (lambda: f(x)))(getattr(special, n)) for n in "erf gammaln expit ndtr ndtri psi j0".split()}
cases |= {
    "gammainc": lambda: special.gammainc(x[:200_000], y[:200_000]),
    "gaussian_filter": lambda: ndi.gaussian_filter(m, 2),
    "uniform_filter": lambda: ndi.uniform_filter(m, 5),
    "maximum_filter": lambda: ndi.maximum_filter(m, 5),
    "median_filter": lambda: ndi.median_filter(m, 3),
    "sobel": lambda: ndi.sobel(m),
    "cdist euclidean": lambda: distance.cdist(a, b),
    "cdist cosine": lambda: distance.cdist(a, b, "cosine"),
    "cdist correlation": lambda: distance.cdist(a, b, "correlation"),
    "lfilter, channels": lambda: signal.lfilter([1, 0.2], [1, -0.5, 0.2], m),
    "sosfilt, channels": lambda: signal.sosfilt(sos, m),
    "sosfiltfilt, channels": lambda: signal.sosfiltfilt(sos, m),
    "rankdata, rows": lambda: stats.rankdata(m, axis=1),
    "zoom": lambda: ndi.zoom(m, 1.2),
    "rotate": lambda: ndi.rotate(m, 30),
    "affine_transform, order 1": lambda: ndi.affine_transform(m, [[0.9, 0.1], [-0.1, 0.9]], order=1),
    "shift": lambda: ndi.shift(m, 2.5),
    "map_coordinates": lambda: ndi.map_coordinates(m, spots),
    "spline_filter": lambda: ndi.spline_filter(m),
    "correlate 5x5": lambda: ndi.correlate(m, np.ones((5, 5))),
    "maximum_filter, footprint": lambda: ndi.maximum_filter(m, footprint=ragged),
    "grey_dilation, structure": lambda: ndi.grey_dilation(m, structure=np.ones((3, 3))),
    "binary_erosion": lambda: ndi.binary_erosion(m > 0.1),
    "binary_opening 5x5": lambda: ndi.binary_opening(m > 0.1, np.ones((5, 5))),
    "pdist euclidean": lambda: distance.pdist(a),
    "pdist cosine": lambda: distance.pdist(a, "cosine"),
    "pdist cityblock": lambda: distance.pdist(a, "cityblock"),
    "KDTree.query": lambda: tree.query(near, 4),
    "KDTree.query_ball_point": lambda: tree.query_ball_point(near, 0.03),
    "savgol_filter": lambda: signal.savgol_filter(m, 11, 3),
    "medfilt2d": lambda: signal.medfilt2d(m, 3),
    "medfilt": lambda: signal.medfilt(m, 3),
    "resample_poly, channels": lambda: signal.resample_poly(m, 3, 2, axis=1),
    "decimate, channels": lambda: signal.decimate(m, 4),
    "fftconvolve, channels": lambda: signal.fftconvolve(m, m[:, :200], axes=1),
    "hilbert, channels": lambda: signal.hilbert(m),
    "fft, rows": lambda: fft.fft(m),
    "fft, columns": lambda: fft.fft(m, axis=0),
    "rfft, rows": lambda: fft.rfft(m),
    "irfft, rows": lambda: fft.irfft(m),
    "fft2": lambda: fft.fft2(m + 0j),
    "rfft2": lambda: fft.rfft2(m),
    "fftconvolve, images": lambda: signal.fftconvolve(m, m[:200, :200]),
    "mannwhitneyu, rows": lambda: stats.mannwhitneyu(m[:, :750], m[:, 750:], axis=1),
    "wilcoxon, rows": lambda: stats.wilcoxon(m - 0.5, axis=1),
    "kruskal, rows": lambda: stats.kruskal(m[:, :750], m[:, 750:], axis=1),
    "gaussian_kde": lambda: kde[0](x[:30_000]),
    "gaussian_kde, 2-D": lambda: kde[1](spots[:, :30_000] / 700),
    "interp1d": lambda: interpolate.interp1d(line, line**2)(x % 1),
    "NearestNDInterpolator": lambda: nearest(near[:, :2]),
    "RegularGridInterpolator 3-D": lambda: grid(near),
}
wanted = sys.argv[2:]
cases = {n: f for n, f in cases.items() if not wanted or any(w in n for w in wanted)}


def once(f):
    start = time.perf_counter()
    f()
    return (time.perf_counter() - start) * 1e3


print(f"median of {ROUNDS} rounds   scipy {scipy.__version__}   {turbosci.threads()} threads")
print(f"{'case':34s}{'scipy ms':>10s}{'turbo ms':>10s}{'faster':>9s}")
ratios = []
for name, f in cases.items():
    plain, turbo = [], []
    for _ in range(ROUNDS + 1):
        # Once more before the clock starts: either engine as it is in the middle
        # of a program, not right after the switch.
        turbosci.uninstall()
        once(f)
        plain.append(once(f))
        turbosci.install()
        once(f)
        turbo.append(once(f))
    p, t = statistics.median(plain[1:]), statistics.median(turbo[1:])
    ratios.append(p / t)
    print(f"{name:34s}{p:10.2f}{t:10.2f}{p / t:8.2f}x")
print(f"{'geometric mean':34s}{statistics.geometric_mean(ratios):28.2f}x")

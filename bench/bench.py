"""scipy as it is against turbosci, engines taking turns. Args: [rounds]"""
import statistics
import sys
import time

import numpy as np
import scipy
import scipy.ndimage as ndi
import scipy.signal as signal
import scipy.special as special
import scipy.stats as stats
from scipy.spatial import distance

import turbosci

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rng = np.random.default_rng(0)
x, y = rng.random(1_000_000) + 0.1, rng.random(1_000_000) + 0.1
m = rng.random((1500, 1500))
a, b = rng.random((3000, 16)), rng.random((2000, 16))
sos = signal.butter(4, 0.1, output="sos")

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
}


def once(f):
    start = time.perf_counter()
    f()
    return (time.perf_counter() - start) * 1e3


print(f"median of {ROUNDS} rounds   scipy {scipy.__version__}   {turbosci.threads()} threads")
print(f"{'case':24s}{'scipy ms':>10s}{'turbo ms':>10s}{'faster':>9s}")
ratios = []
for name, f in cases.items():
    plain, turbo = [], []
    for _ in range(ROUNDS + 1):
        turbosci.uninstall()
        plain.append(once(f))
        turbosci.install()
        turbo.append(once(f))
    p, t = statistics.median(plain[1:]), statistics.median(turbo[1:])
    ratios.append(p / t)
    print(f"{name:24s}{p:10.2f}{t:10.2f}{p / t:8.2f}x")
print(f"{'geometric mean':24s}{statistics.geometric_mean(ratios):28.2f}x")

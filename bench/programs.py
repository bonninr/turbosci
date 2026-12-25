"""What people write with scipy: the well-known examples and everyday jobs, on
made-up data of a realistic size."""
import numpy as np
from scipy import cluster, fft, integrate, interpolate, linalg, ndimage, optimize, signal, sparse, spatial, special, stats
from scipy.sparse import csgraph
from scipy.sparse import linalg as sparse_linalg

from harness import main, program


def heart(minutes=30, rate=360):
    r, n = np.random.default_rng(0), minutes * 60 * rate
    beats = np.cumsum(r.normal(0.8, 0.04, int(minutes * 60 / 0.8) + 50) * rate).astype(int)
    line = np.zeros(n)
    line[beats[beats < n]] = 1
    wave = signal.windows.gaussian(41, 4) - 0.25 * signal.windows.gaussian(41, 12)
    t = np.arange(n) / rate
    return np.convolve(line, wave, "same") + 0.3 * np.sin(2 * np.pi * 0.3 * t) + 0.05 * np.sin(2 * np.pi * 50 * t) + r.normal(0, 0.03, n), rate


@program(heart)
def heartbeat(x, rate):
    """Half an hour of an ECG: filter, find the beats, rate and spectrum."""
    clean = signal.sosfiltfilt(signal.butter(4, [0.5, 40], "bandpass", fs=rate, output="sos"), x)
    b, a = signal.iirnotch(50, 30, rate)
    clean = signal.filtfilt(b, a, clean)
    peaks, _ = signal.find_peaks(clean, height=0.4, distance=int(0.4 * rate))
    gaps = np.diff(peaks) / rate
    f, power = signal.welch(clean, rate, nperseg=2048)
    even = interpolate.interp1d(peaks[1:] / rate, gaps, kind="cubic")(np.arange(peaks[1] / rate, peaks[-1] / rate, 0.25))
    return peaks, 60 / gaps.mean(), gaps.std(), power, signal.welch(even, 4, nperseg=256)[1], signal.spectrogram(clean, rate)[2]


def photo(height=1024, width=1536):
    r = np.random.default_rng(1)
    y, x = np.mgrid[0:height, 0:width] / 150.0
    image = 120 + 60 * np.sin(x) * np.cos(y) + 40 * (np.hypot(x - 5, y - 3) < 2) + r.normal(0, 8, (height, width))
    spots = r.random((height, width))
    image[spots < 0.01], image[spots > 0.99] = 0, 255
    return (image.clip(0, 255),)


@program(photo)
def photo_repair(image):
    """Take out dead pixels and noise, sharpen, find edges, turn and shrink."""
    clean = ndimage.median_filter(image, size=3)
    soft = ndimage.gaussian_filter(clean, 2)
    sharp = clean + 1.5 * (clean - soft)
    edges = np.hypot(ndimage.sobel(soft, 0), ndimage.sobel(soft, 1))
    turned = ndimage.rotate(sharp, 3, reshape=False, order=1)
    waves = fft.fft2(image)
    keep = ndimage.fourier_gaussian(waves, 1.5)
    return sharp, edges, ndimage.zoom(turned, 0.5, order=1), fft.ifft2(keep).real


def cells(size=2048, count=900):
    r = np.random.default_rng(2)
    image = np.zeros((size, size))
    y, x = r.integers(20, size - 20, (2, count))
    image[y, x] = r.uniform(200, 500, count)
    return (ndimage.gaussian_filter(image, 6) * 60 + r.normal(10, 2, (size, size)),)


@program(cells)
def count_cells(image):
    """A microscope picture: background, threshold, opening, label, measure."""
    flat = ndimage.gaussian_filter(image, 2) - ndimage.uniform_filter(image, 101)
    mask = flat > flat.mean() + 1.5 * flat.std()
    mask = ndimage.binary_fill_holes(ndimage.binary_opening(mask, iterations=2))
    labels, found = ndimage.label(mask)
    which = np.arange(1, found + 1)
    away = ndimage.distance_transform_edt(mask)
    peaks = (away == ndimage.maximum_filter(away, 15)) & mask
    return labels, ndimage.sum_labels(mask, labels, which), ndimage.mean(image, labels, which), np.array(ndimage.center_of_mass(image, labels, which)), peaks.sum(), len(ndimage.find_objects(labels))


def recording(seconds=30, rate=44_100):
    r = np.random.default_rng(3)
    t = np.arange(seconds * rate) / rate
    x = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((220, 440, 660, 1760), 1)) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    return np.stack([x + r.normal(0, 0.2, len(t)), 0.8 * x + r.normal(0, 0.2, len(t))]), rate


@program(recording)
def audio(x, rate):
    """Half a minute in stereo: filter, other rate, spectrogram, echo, loudness."""
    voice = signal.sosfilt(signal.butter(6, [100, 8000], "bandpass", fs=rate, output="sos"), x, axis=-1)
    lower = signal.resample_poly(voice, 160, 441, axis=-1)
    f, t, s = signal.stft(lower, 16_000, nperseg=512)
    room = np.exp(-np.arange(rate // 2) / 4_000) * np.random.default_rng(4).normal(size=rate // 2)
    echo = signal.fftconvolve(voice, room[None], mode="same", axes=-1)
    loud = np.sqrt(ndimage.uniform_filter1d(voice**2, 1024, axis=-1))
    return lower, np.abs(s), echo, loud, np.abs(signal.hilbert(lower, axis=-1))


def machine(rows=64, n=65_536):
    r, t = np.random.default_rng(5), np.arange(n) / 25_600
    hits = np.sin(2 * np.pi * 3_000 * t) * (np.sin(2 * np.pi * 87 * t) > 0.98)
    return r.normal(0, 0.5, (rows, n)) + hits, 25_600


@program(machine)
def bearing_fault(x, rate):
    """64 vibration records: envelope spectrum and the usual indicators."""
    band = signal.sosfiltfilt(signal.butter(4, [2_000, 4_000], "bandpass", fs=rate, output="sos"), x, axis=-1)
    envelope = np.abs(signal.hilbert(band, axis=-1))
    spectrum = np.abs(fft.rfft(envelope - envelope.mean(axis=-1, keepdims=True), axis=-1))
    return spectrum.argmax(axis=-1), stats.kurtosis(x, axis=-1), stats.skew(x, axis=-1), signal.welch(x, rate, nperseg=4096, axis=-1)[1]


def test_groups():
    r = np.random.default_rng(6)
    return r.lognormal(3.00, 0.8, 50_000), r.lognormal(3.02, 0.8, 50_000)


@program(test_groups)
def ab_test(a, b):
    """Did the new page sell more?"""
    seen = stats.bootstrap((a, b), lambda x, y, axis: y.mean(axis=axis) - x.mean(axis=axis), n_resamples=500, batch=50, method="percentile", rng=np.random.default_rng(0))
    where = np.linspace(0, 200, 400)
    return tuple(stats.ttest_ind(a, b, equal_var=False)), tuple(stats.mannwhitneyu(a, b)), tuple(stats.ks_2samp(a, b)), seen.confidence_interval.low, seen.confidence_interval.high, stats.gaussian_kde(a)(where), stats.gaussian_kde(b)(where), stats.chi2_contingency([[1200, 48_800], [1290, 48_710]])[1]


def town():
    r = np.random.default_rng(7)
    return r.uniform(0, 100, (20_000, 2)), r.uniform(0, 100, (200_000, 2))


@program(town)
def nearest_shops(shops, homes):
    tree = spatial.KDTree(shops)
    distance, which = tree.query(homes, k=3)
    return distance, which, tree.query_ball_point(homes, 1.0, return_length=True), len(tree.query_pairs(0.3))


@program(lambda: (np.random.default_rng(8).normal(size=(3_000, 8)) + np.repeat(np.random.default_rng(9).uniform(-8, 8, (6, 8)), 500, axis=0),))
def customer_groups(x):
    away = spatial.distance.pdist(x)
    tree = cluster.hierarchy.linkage(away, "average")
    return tree, cluster.hierarchy.fcluster(tree, 6, "maxclust"), spatial.distance.cdist(x, x[:200], "cosine")


def weather():
    r = np.random.default_rng(10)
    coarse = ndimage.gaussian_filter(r.normal(0, 30, (24, 121, 240)), (2, 4, 4)) + 15
    axes = np.arange(24.0), np.linspace(-90, 90, 121), np.linspace(0, 358.5, 240)
    return axes, coarse, np.column_stack([r.uniform(0, 23, 300_000), r.uniform(-90, 90, 300_000), r.uniform(0, 358, 300_000)])


@program(weather)
def weather_map(axes, field, places):
    """Temperatures of a day: at stations, on a finer map, smoothed over time."""
    at = interpolate.RegularGridInterpolator(axes, field)(places)
    fine = ndimage.zoom(field[12], 5, order=3)
    smooth = ndimage.gaussian_filter1d(field, 1.5, axis=0)
    return at, fine, smooth, interpolate.CubicSpline(axes[0], field[:, 60, :])(np.linspace(0, 23, 200))


@program(lambda: (np.linspace(0, 10, 100_000), np.random.default_rng(11).normal(0, 0.1, 100_000)))
def fit_a_curve(t, noise):
    """Decay with a wave; the function is numpy code of the user."""

    def model(t, a, b, c, d):
        return a * np.exp(-b * t) * np.cos(c * t) + d

    return tuple(optimize.curve_fit(model, t, model(t, 2.5, 0.3, 4.0, 0.5) + noise, p0=[2, 0.2, 3.9, 0]))


@program(lambda: ())
def lorenz():
    """The function is Python code of the user, called step by step."""

    def f(t, s):
        x, y, z = s
        return 10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z

    return integrate.solve_ivp(f, (0, 40), [1, 1, 1], t_eval=np.linspace(0, 40, 4_000), rtol=1e-8).y


def brain(channels=32, seconds=60, rate=256):
    r = np.random.default_rng(20)
    t = np.arange(seconds * rate) / rate
    return np.array([np.sin(2 * np.pi * (10 + k / 16) * t) + 0.5 * np.sin(2 * np.pi * 20 * t + k) for k in range(channels)]) + r.normal(0, 1, (channels, t.size)), rate


@program(brain)
def brain_waves(x, rate):
    """An EEG: bands of every channel, their power, phase and coherence."""
    b, a = signal.butter(4, [1, 45], "bandpass", fs=rate)
    clean = signal.filtfilt(b, a, signal.detrend(x, axis=1), axis=1)
    f, power = signal.welch(clean, rate, nperseg=2 * rate, axis=1)
    bands = {name: integrate.simpson(power[:, (f >= lo) & (f <= hi)], dx=f[1], axis=1) for name, lo, hi in (("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30))}
    alpha = signal.hilbert(signal.sosfiltfilt(signal.butter(4, [8, 13], "bandpass", fs=rate, output="sos"), clean, axis=1), axis=1)
    phase = np.angle(alpha)
    locked = np.array([[np.abs(np.exp(1j * (phase[i] - phase[j])).mean()) for j in range(8)] for i in range(8)])
    return bands, np.abs(alpha).mean(axis=1), locked, signal.coherence(clean[0], clean[1], rate, nperseg=256)[1], stats.zscore(clean, axis=1).max(axis=1)


def coins(size=1024):
    r = np.random.default_rng(21)
    y, x = np.mgrid[0:size, 0:size]
    image = np.zeros((size, size))
    for cy, cx, radius in zip(r.uniform(0, size, 150), r.uniform(0, size, 150), r.uniform(15, 40, 150)):
        lo, hi, left, right = (int(np.clip(v, 0, size)) for v in (cy - 41, cy + 41, cx - 41, cx + 41))
        image[lo:hi, left:right][(y[lo:hi, left:right] - cy) ** 2 + (x[lo:hi, left:right] - cx) ** 2 < radius**2] = 150
    return (image + r.normal(50, 12, image.shape)).clip(0, 255).astype(np.uint8),


@program(coins)
def touching_coins(image):
    """Coins told apart by their distance to the background, and outlines."""
    smooth = ndimage.gaussian_filter(image.astype(float), 2)
    inside = ndimage.binary_opening(smooth > 110, iterations=2)
    depth = ndimage.distance_transform_edt(inside)
    peak = (depth == ndimage.maximum_filter(depth, 25)) & (depth > 8)
    marks, count = ndimage.label(peak)
    whose = ndimage.distance_transform_edt(marks == 0, return_distances=False, return_indices=True)
    regions = marks[tuple(whose)] * inside
    gx, gy = ndimage.sobel(smooth, 1), ndimage.sobel(smooth, 0)
    size = np.hypot(gx, gy)
    weak, strong = size > 60, size > 120
    parts, n = ndimage.label(weak, np.ones((3, 3)))
    kept = np.zeros(n + 1, bool)
    kept[np.unique(parts[strong])] = True
    kept[0] = False
    return regions, count, ndimage.sum(inside, regions, np.arange(1, count + 1)), ndimage.center_of_mass(inside, regions, np.arange(1, 20)), kept[parts]


@program(lambda: (coins(1024)[0].astype(float), coins(1024)[0][300:364, 400:464].astype(float)))
def find_a_picture(image, part):
    """Template matching, and the shift between two pictures."""
    part = part - part.mean()
    found = signal.fftconvolve(image, part[::-1, ::-1], mode="same")
    mean = ndimage.uniform_filter(image, 64)
    spread = np.sqrt(np.maximum(ndimage.uniform_filter(image**2, 64) - mean**2, 1e-9))
    score = found / (spread * part.std() * part.size)
    moved = np.roll(image, (13, -21), axis=(0, 1))
    cross = np.abs(fft.ifft2(fft.fft2(image) * np.conj(fft.fft2(moved))))
    return np.unravel_index(score.argmax(), score.shape), score, np.unravel_index(cross.argmax(), cross.shape)


@program(lambda: (np.asarray(coins(1024)[0], float),))
def jpeg(image):
    """A picture kept as cosines of blocks of 8 x 8, and as a whole."""
    blocks = image.reshape(128, 8, 128, 8).transpose(0, 2, 1, 3) - 128
    table = 1 + (np.arange(8)[:, None] + np.arange(8)) * 5.0
    waves = np.round(fft.dctn(blocks, axes=(2, 3), norm="ortho") / table)
    back = fft.idctn(waves * table, axes=(2, 3), norm="ortho") + 128
    whole = fft.dctn(image, norm="ortho")
    whole[np.abs(whole) < np.percentile(np.abs(whole), 95)] = 0
    return (waves == 0).mean(), back.transpose(0, 2, 1, 3).reshape(1024, 1024).clip(0, 255).astype(np.uint8), fft.idctn(whole, norm="ortho")


@program(lambda: ())
def chromatogram():
    """Peaks of a chemical analysis: baseline, smoothing, areas, fits."""
    r = np.random.default_rng(22)
    t = np.linspace(0, 60, 60_000)
    x = 2 + 0.05 * t + r.normal(0, 0.05, t.size)
    for at, high, wide in zip(r.uniform(2, 58, 40), r.uniform(1, 20, 40), r.uniform(0.05, 0.2, 40)):
        x += high * np.exp(-((t - at) ** 2) / (2 * wide**2))
    smooth = signal.savgol_filter(x, 51, 3)
    base = ndimage.minimum_filter1d(smooth, 5_001)
    base = ndimage.uniform_filter1d(base, 5_001)
    clean = smooth - base
    peaks, shape = signal.find_peaks(clean, height=0.5, prominence=0.5, width=20)
    width = signal.peak_widths(clean, peaks, rel_height=0.5)
    area = [integrate.trapezoid(clean[int(a) : int(b) + 1], t[int(a) : int(b) + 1]) for a, b in zip(shape["left_ips"], shape["right_ips"])]

    def bell(t, a, m, s):
        return a * np.exp(-((t - m) ** 2) / (2 * s**2))

    fits = [optimize.curve_fit(bell, t[p - 200 : p + 200], clean[p - 200 : p + 200], p0=[clean[p], t[p], 0.1])[0] for p in peaks if 200 <= p < t.size - 200]
    return peaks, shape["prominences"], width[0], np.array(area), np.array(fits)


@program(lambda: ())
def epidemic():
    """SIR and predator-prey models for many rates, with odeint and solve_ivp."""
    def sir(y, t, beta, gamma):
        s, i, r = y
        return -beta * s * i, beta * s * i - gamma * i, gamma * i

    def hunt(t, z):
        x, y = z
        return [1.5 * x - x * y, -3 * y + x * y]

    t = np.linspace(0, 160, 161)
    curves = [integrate.odeint(sir, (0.999, 0.001, 0), t, args=(beta, 0.1)) for beta in np.linspace(0.15, 0.5, 20)]
    found = integrate.solve_ivp(hunt, (0, 15), [10, 5], dense_output=True, rtol=1e-8)
    return np.array(curves), found.sol(np.linspace(0, 15, 300)), found.nfev


@program(lambda: ())
def minimize_functions():
    """The usual test functions, by the usual methods."""
    x0 = np.array([1.3, 0.7, 0.8, 1.9, 1.2])
    found = [optimize.minimize(optimize.rosen, x0, method=m, options=o).x for m, o in (("Nelder-Mead", {"xatol": 1e-8}), ("BFGS", {}), ("Powell", {}), ("L-BFGS-B", {}))]
    found.append(optimize.minimize(optimize.rosen, x0, method="Newton-CG", jac=optimize.rosen_der, hess=optimize.rosen_hess).x)
    limits = ({"type": "ineq", "fun": lambda x: x[0] - 2 * x[1] + 2}, {"type": "ineq", "fun": lambda x: -x[0] - 2 * x[1] + 6})
    found.append(optimize.minimize(lambda x: (x[0] - 1) ** 2 + (x[1] - 2.5) ** 2, (2, 0), method="SLSQP", bounds=((0, None), (0, None)), constraints=limits).x)
    roots = [optimize.brentq(lambda x: np.cos(x) - k * x, 0, 2) for k in np.linspace(0.5, 3, 200)]
    best = optimize.differential_evolution(lambda x: 20 + (x**2 - 10 * np.cos(2 * np.pi * x)).sum(), [(-5, 5)] * 2, seed=1, maxiter=60)
    return found, np.array(roots), best.x, optimize.fsolve(lambda v: [v[0] * np.cos(v[1]) - 4, v[0] * v[1] - v[1] - 5], [1, 1])


@program(lambda: (np.random.default_rng(23).random((800, 800)), np.random.default_rng(24).random((60, 80))))
def who_does_what(cost, need):
    """Jobs given to workers, and goods sent from plants to towns."""
    row, column = optimize.linear_sum_assignment(cost)
    supply, demand = np.full(60, 100.0), np.full(80, 60.0)
    a = sparse.vstack([sparse.kron(sparse.eye(60), np.ones((1, 80))), -sparse.kron(np.ones((1, 60)), sparse.eye(80))]).tocsr()
    best = optimize.linprog(need.ravel(), A_ub=a, b_ub=np.r_[supply, -demand], method="highs")
    return column, cost[row, column].sum(), best.fun


def links(n=200_000, m=1_500_000):
    r = np.random.default_rng(25)
    return sparse.csr_array((np.ones(m), ((n * r.random(m) ** 2).astype(int), r.integers(0, n, m))), shape=(n, n)),


@program(links)
def rank_the_web(link):
    """PageRank, parts and hops of a graph with 1.5 million links."""
    n = link.shape[0]
    out = link.sum(axis=0)
    step = link @ sparse.diags_array(1 / np.maximum(out, 1))
    rank = np.full(n, 1 / n)
    for _ in range(40):
        rank = 0.85 * (step @ rank) + 0.15 / n + 0.85 * rank[out == 0].sum() / n
    count, part = csgraph.connected_components(link, directed=False)
    hops = csgraph.dijkstra(link, unweighted=True, indices=[0, 1])
    return rank, count, part, hops, (link + link.T).nnz


@program(lambda: ())
def heat_equation():
    """Poisson's equation on 250 x 250 points: made, solved directly and in steps."""
    n = 250
    line = sparse.diags_array([-np.ones(n - 1), 4 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1])
    a = (sparse.kron(sparse.eye_array(n), line) + sparse.kron(sparse.diags_array([-np.ones(n - 1), -np.ones(n - 1)], offsets=[-1, 1]), sparse.eye_array(n))).tocsc()
    y, x = np.mgrid[0:n, 0:n] / n
    b = (np.sin(np.pi * x) * np.sin(2 * np.pi * y)).ravel() / n**2
    direct = sparse_linalg.spsolve(a, b)
    steps, state = sparse_linalg.cg(a.tocsr(), b, rtol=1e-8)
    return direct, steps, state, np.abs(a @ steps - b).max()


def articles():
    r = np.random.default_rng(26)
    n = 1_200_000
    return sparse.csr_array((np.ones(n), (r.integers(0, 20_000, n), (30_000 * r.random(n) ** 3).astype(int))), shape=(20_000, 30_000)),


@program(articles)
def similar_articles(count):
    """tf-idf of 20,000 articles, topics by svds, and the closest ones."""
    df = np.bincount(count.indices, minlength=30_000)
    weight = count.multiply(np.log(20_001 / (df + 1)) + 1).tocsr()
    size = np.sqrt(weight.multiply(weight).sum(axis=1))
    weight = sparse.diags_array(1 / np.maximum(size, 1e-12)) @ weight
    alike = (weight[:200] @ weight.T).toarray()
    u, s, v = sparse_linalg.svds(weight, k=10, random_state=0)
    return np.argsort(-alike, axis=1, kind="stable")[:, :5], np.sort(s), np.abs(u).max(axis=0)[np.argsort(s)], weight.sum(axis=0)


@program(lambda: (np.random.default_rng(27).normal(size=(4_000, 2)), np.random.default_rng(28).uniform(-2, 2, (100_000, 2))))
def rivers_and_rain(station, place):
    """Measurements of stations spread over a map, and the areas around them."""
    value = np.sin(2 * station[:, 0]) + np.cos(station[:, 1])
    grid = np.mgrid[-2:2:200j, -2:2:200j].reshape(2, -1).T
    linear = interpolate.griddata(station, value, grid, method="linear")
    near = interpolate.griddata(station, value, place, method="nearest")
    smooth = interpolate.RBFInterpolator(station[:1_000], value[:1_000], neighbors=30)(grid[::10])
    mesh, hull = spatial.Delaunay(station), spatial.ConvexHull(station)
    return linear, near, smooth, mesh.find_simplex(place), hull.volume, spatial.Voronoi(station).vertices.shape


def blobs():
    r = np.random.default_rng(29)
    return np.concatenate([r.normal(c, 0.3, (3_000, 2)) for c in ((0, 0), (3, 3), (0, 4), (4, 0), (2, 7))] + [r.uniform(-2, 8, (1_000, 2))]),


@program(blobs)
def dense_places(x):
    """DBSCAN out of a tree of neighbours."""
    tree = spatial.KDTree(x)
    near = tree.query_ball_point(x, 0.15)
    core = np.array([len(v) >= 10 for v in near])
    pairs = tree.query_pairs(0.15, output_type="ndarray")
    both = pairs[core[pairs].all(axis=1)]
    graph = sparse.coo_array((np.ones(len(both)), (both[:, 0], both[:, 1])), shape=(len(x), len(x)))
    _, group = csgraph.connected_components(graph, directed=False)
    group[~core] = -1
    far, _ = tree.query(x, k=10)
    return group, np.sort(far[:, -1]), tree.count_neighbors(tree, [0.1, 0.5, 1.0])


@program(lambda: (np.random.default_rng(30).gamma(2.0, 3.0, 20_000), np.random.default_rng(31).normal(10, 2, 20_000)))
def which_distribution(a, b):
    """Distributions fitted to data, compared and tested."""
    fits = {d.name: d.fit(a[:5_000], floc=0) for d in (stats.gamma, stats.lognorm, stats.weibull_min)}
    tests = [stats.kstest(a, name, args=args) for name, args in fits.items()]
    q = np.linspace(0.001, 0.999, 999)
    x = np.linspace(-5, 5, 200_000)
    return {
        "fits": fits, "tests": [(t.statistic, t.pvalue) for t in tests], "normal": stats.norm.fit(b),
        "curves": [stats.norm.pdf(x), stats.norm.cdf(x), stats.t.sf(x, 7), stats.gamma.pdf(x + 5, 2, scale=3)],
        "quantiles": [stats.norm.ppf(q), stats.gamma.ppf(q, 2, scale=3), stats.beta.ppf(q, 2, 5)],
        "shape": [stats.shapiro(b[:4_000]).pvalue, stats.anderson(b, "norm").statistic, stats.probplot(b)[1]],
        "dense": stats.gaussian_kde(a[:5_000])(np.linspace(0, 30, 500)),
    }


def survey():
    r = np.random.default_rng(32)
    x = r.normal(size=(3_000, 25)) @ r.normal(size=(25, 25)) * 0.3 + r.normal(size=(3_000, 25))
    return x, r.integers(0, 4, 3_000), r.integers(0, 3, 3_000)


@program(survey)
def survey_answers(x, group, answer):
    """Every column tested against every other and against groups."""
    parts = [x[group == g] for g in range(4)]
    pearson = np.array([[stats.pearsonr(x[:, i], x[:, j])[0] for j in range(12)] for i in range(12)])
    rank, p = stats.spearmanr(x)
    table = np.array([[np.sum((group == g) & (answer == a)) for a in range(3)] for g in range(4)])
    chi = stats.chi2_contingency(table)
    kruskal = [stats.kruskal(*(part[:, k] for part in parts)).pvalue for k in range(25)]
    lines = [stats.linregress(x[:, 0], x[:, k])[:3] for k in range(25)]
    turned = stats.permutation_test((x[:200, 0], x[:200, 1]), lambda a, b, axis: a.mean(axis=axis) - b.mean(axis=axis), n_resamples=2_000, vectorized=True, rng=np.random.default_rng(1))
    return pearson, rank, p, chi[:3], stats.f_oneway(*parts).pvalue, np.array(kruskal), np.array(lines), stats.ttest_ind(parts[0], parts[1], equal_var=False).pvalue, turned.pvalue, stats.kendalltau(x[:, 0], x[:, 1])[0], stats.tukey_hsd(*(part[:, 0] for part in parts)).pvalue


@program(lambda: (np.random.default_rng(33).normal(size=(400, 3)).cumsum(axis=0), np.random.default_rng(34).normal(0, 0.3, 5_000)))
def smooth_curves(track, noise):
    """Splines: a path in space, a noisy series, a surface."""
    knots, u = interpolate.splprep(track.T, s=50)
    path = np.array(interpolate.splev(np.linspace(0, 1, 20_000), knots))
    bend = np.array(interpolate.splev(np.linspace(0, 1, 20_000), knots, der=2))
    t = np.linspace(0, 20, 5_000)
    y = np.sin(t) + noise
    soft = interpolate.UnivariateSpline(t, y, s=5_000 * 0.09)
    cubic = interpolate.CubicSpline(t[::50], y[::50])
    grid = np.linspace(-3, 3, 60)
    surface = interpolate.RectBivariateSpline(grid, grid, np.sinc(np.hypot(*np.meshgrid(grid, grid))))
    fine = np.linspace(-3, 3, 600)
    return path, bend, soft(t), soft.integral(0, 20), cubic(t), cubic(t, 1), interpolate.PchipInterpolator(t[::50], y[::50])(t), surface(fine, fine), interpolate.make_smoothing_spline(t, y)(t)


@program(lambda: ())
def integrals():
    """Areas, by function and by samples: many small calls."""
    def bell(x, s):
        return np.exp(-(x**2) / (2 * s**2)) / (s * np.sqrt(2 * np.pi))

    one = [integrate.quad(bell, -np.inf, np.inf, args=(s,))[0] for s in np.linspace(0.5, 3, 150)]
    two = integrate.dblquad(lambda y, x: x * y**2 * np.exp(-x), 0, 2, 0, 1)[0]
    x = np.linspace(0, 10, 1_000_001)
    y = np.sin(x) * np.exp(-x / 5)
    return one, two, integrate.simpson(y, x=x), integrate.trapezoid(y, x), integrate.cumulative_trapezoid(y, x, initial=0), special.jv(1, x[::10]), special.gammaln(x + 1), special.erf(x)


@program(lambda: ())
def radio():
    """An FM signal sent, disturbed, received and measured."""
    rate, r = 250_000, np.random.default_rng(35)
    t = np.arange(2 * rate) / rate
    music = signal.chirp(t, 300, 2, 3_000) * 0.5 + 0.3 * np.sin(2 * np.pi * 440 * t)
    phase = 2 * np.pi * 75_000 * integrate.cumulative_trapezoid(music, dx=1 / rate, initial=0)
    wave = np.exp(1j * phase) * np.exp(2j * np.pi * 20_000 * t) + (r.normal(0, 0.1, t.size) + 1j * r.normal(0, 0.1, t.size))
    base = signal.lfilter(signal.firwin(129, 100_000, fs=rate), 1, wave * np.exp(-2j * np.pi * 20_000 * t))
    heard = np.diff(np.unwrap(np.angle(base))) * rate / (2 * np.pi * 75_000)
    low = signal.decimate(signal.decimate(heard, 5, ftype="fir"), 2)
    f, when, power = signal.stft(low, 25_000, nperseg=512)
    clean = signal.wiener(low, 9)
    lag = signal.correlation_lags(low.size, low.size)[signal.correlate(low, clean).argmax()]
    return low, np.abs(power), clean, lag, signal.freqz(signal.firwin(129, 100_000, fs=rate), worN=8_000)[1]


@program(lambda: (np.random.default_rng(36).normal(size=(4_000, 300)),))
def matrices(x):
    """Least squares, factors and functions of matrices."""
    y = x @ np.arange(300.0) + 1
    fit = linalg.lstsq(x, y)[0]
    cov = x.T @ x / len(x)
    values, vectors = linalg.eigh(cov, subset_by_index=[290, 299])
    c = linalg.cho_factor(cov)
    p, l, u = linalg.lu(cov)
    small = np.random.default_rng(37).normal(size=(60, 60)) / 10
    return fit, values, linalg.cho_solve(c, y[:300]), np.abs(np.diag(u)).sum(), linalg.expm(small), linalg.toeplitz(np.arange(500.0)).sum(), linalg.det(small), linalg.svdvals(x)[:5], linalg.solve_toeplitz(0.5 ** np.arange(1_000.0), np.ones(1_000))


@program(lambda: ())
def star_light():
    """Periods of stars: uneven times, spectra, folded curves."""
    r = np.random.default_rng(38)
    t = np.sort(r.uniform(0, 100, 2_000))
    f = np.linspace(0.05, 5, 5_000)
    periods = []
    for k in range(4):
        y = np.sin(2 * np.pi * (0.7 + k / 3) * t) + r.normal(0, 0.5, t.size)
        power = signal.lombscargle(t, y - y.mean(), 2 * np.pi * f, normalize=True)
        periods.append(1 / f[power.argmax()])
    folded = np.sort((t / periods[0]) % 1)
    means = stats.binned_statistic((t / periods[0]) % 1, y, "mean", bins=50)[0]
    return np.array(periods), power, folded, means, signal.medfilt(y, 15)


def volume():
    r = np.random.default_rng(39)
    z, y, x = np.mgrid[0:96, 0:160, 0:160]
    return ((((z - 48) / 30) ** 2 + ((y - 80) / 60) ** 2 + ((x - 80) / 50) ** 2 < 1) * 100.0 + r.normal(0, 20, z.shape)).astype(np.float32),


@program(volume)
def body_scan(x):
    """A volume of a scanner: noise, resolution, organ, surface."""
    soft = ndimage.gaussian_filter(x, 1.5)
    calm = ndimage.median_filter(x, 3)
    same = ndimage.zoom(soft, (1.25, 0.75, 0.75), order=1)
    turned = ndimage.rotate(soft, 15, axes=(1, 2), reshape=False, order=3)
    body, n = ndimage.label(soft > 50)
    size = ndimage.sum_labels(np.ones_like(soft), body, np.arange(1, n + 1))
    body = ndimage.binary_fill_holes(body == size.argmax() + 1)
    skin = body ^ ndimage.binary_erosion(body)
    line = ndimage.map_coordinates(soft, np.linspace([0, 0, 0], [95, 159, 159], 500).T, order=1)
    return calm, same, turned, size, skin.sum(), line, ndimage.gaussian_gradient_magnitude(x, 1)


@program(lambda: ())
def probability_of_words():
    """A mixture of Gaussians by EM, in logarithms."""
    r = np.random.default_rng(40)
    x = np.concatenate([r.multivariate_normal(m, np.eye(4) * s, 5_000) for m, s in ((np.zeros(4), 1), (np.full(4, 3.0), 0.5), (np.arange(4.0), 2))])
    mean, cov, share = x[[0, 6_000, 12_000]], np.array([np.eye(4)] * 3), np.full(3, 1 / 3)
    for _ in range(30):
        logs = np.array([stats.multivariate_normal(m, c).logpdf(x) for m, c in zip(mean, cov)]).T + np.log(share)
        p = special.softmax(logs, axis=1)
        whole = special.logsumexp(logs, axis=1).sum()
        weight = p.sum(axis=0)
        share, mean = weight / len(x), (p.T @ x) / weight[:, None]
        cov = np.array([(p[:, k, None] * (x - mean[k])).T @ (x - mean[k]) / weight[k] + 1e-6 * np.eye(4) for k in range(3)])
    return mean, cov, share, whole, stats.entropy(p, axis=1)


if __name__ == "__main__":
    import more_programs  # noqa: F401

    main("turbosci,turbonum")

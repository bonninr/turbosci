"""More of what people write with scipy: signals, pictures, statistics, graphs,
fits and equations, after well-known tutorials, on made-up data."""
import numpy as np
from scipy import cluster, fft, integrate, interpolate, linalg, ndimage, optimize, signal, sparse, spatial, special, stats
from scipy.sparse import csgraph

from harness import program


def steps_of_a_walk(seconds=1_800, rate=100):
    r = np.random.default_rng(201)
    t = np.arange(seconds * rate) / rate
    beat = 1.8 + 0.1 * np.sin(t / 60)
    phase = 2 * np.pi * np.cumsum(beat) / rate
    return t, np.stack([np.sin(phase), 0.5 * np.sin(2 * phase + 1), 9.81 + 0.8 * np.cos(phase)], axis=1) + r.normal(0, 0.3, (t.size, 3)), rate


@program(steps_of_a_walk)
def step_counter(t, moved, rate):
    """Half an hour of a telephone's accelerometer: steps, rhythm, features."""
    size = np.linalg.norm(moved, axis=1)
    b, a = signal.butter(4, [0.5, 5], btype="band", fs=rate)
    clean = signal.filtfilt(b, a, size - size.mean())
    peaks, _ = signal.find_peaks(clean, height=0.1, distance=rate // 4)
    f, power = signal.welch(clean, rate, nperseg=1024)
    windows = moved[: len(moved) // 200 * 200].reshape(-1, 200, 3)
    features = np.concatenate([windows.mean(1), windows.std(1), stats.skew(windows, axis=1), stats.kurtosis(windows, axis=1), stats.iqr(windows, axis=1)], axis=1)
    return len(peaks), np.diff(peaks).mean() / rate, f[power.argmax()], features, signal.detrend(size)[:1000]


@program(lambda: (np.random.default_rng(202).normal(size=(24, 200_000)),))
def earthquakes(records):
    """Records of 24 stations: trigger, arrival by correlation, spectra."""
    records = records.copy()
    shape = signal.windows.tukey(400) * np.sin(np.arange(400) / 4)
    for k in range(24):
        records[k, 90_000 + 37 * k : 90_400 + 37 * k] += 6 * shape
    sos = signal.butter(4, [0.02, 0.2], btype="band", output="sos")
    clean = signal.sosfilt(sos, records, axis=1)
    short = ndimage.uniform_filter1d(clean**2, 100, axis=1)
    long = ndimage.uniform_filter1d(clean**2, 4_000, axis=1)
    ratio = short / long
    lag = [signal.correlate(clean[k, 80_000:100_000], clean[0, 80_000:100_000], mode="full", method="fft").argmax() - 19_999 for k in range(24)]
    slow = signal.decimate(clean, 5, axis=1)
    f, power = signal.periodogram(slow, axis=1)
    return ratio.argmax(axis=1), np.array(lag), slow[:, ::100], power.mean(axis=0)[:200], np.abs(signal.hilbert(clean[0]))[::100]


@program(lambda: (np.random.default_rng(203).normal(size=2**17),))
def filter_design(x):
    """Filters of many kinds designed, looked at and used."""
    found = []
    for order in (3, 5, 8):
        for kind in ("butter", "cheby1", "ellip", "bessel"):
            sos = signal.iirfilter(order, 0.2, rp=1, rs=40, btype="low", ftype=kind, output="sos")
            w, h = signal.sosfreqz(sos, 512)
            found.append((np.abs(h[100]), signal.sosfiltfilt(sos, x).std()))
    fir = [signal.firwin(n, 0.3, window=w) for n in (31, 101, 301) for w in ("hamming", "blackman", ("kaiser", 8.0))]
    out = [signal.lfilter(h, 1.0, x)[-1000:] for h in fir]
    best = signal.remez(61, [0, 0.1, 0.15, 0.5], [1, 0])
    b, a = signal.iirnotch(0.1, 30)
    return np.array(found), out, signal.oaconvolve(x, best)[:1000], signal.freqz(b, a, 256)[1], signal.savgol_filter(x, 31, 3)[:1000], signal.group_delay((b, a), 64)[1]


@program(lambda: (np.random.default_rng(204).normal(size=60_000) + np.sin(np.arange(60_000) ** 1.5 / 4_000),))
def chirps(x):
    """Time and frequency: short spectra and back, wavelets by hand."""
    f, t, z = signal.stft(x, nperseg=512, noverlap=384)
    _, back = signal.istft(np.where(np.abs(z) > 0.05, z, 0), nperseg=512, noverlap=384)
    scales, rows = np.geomspace(4, 128, 24), []
    for s in scales:
        u = np.arange(-4 * s, 4 * s + 1) / s
        rows.append(signal.fftconvolve(x, np.exp(-(u**2) / 2) * np.exp(5j * u) / np.sqrt(s), mode="same"))
    power = np.abs(np.array(rows)) ** 2
    f2, t2, s2 = signal.spectrogram(x, nperseg=256)
    return back[:60_000], power[:, ::50], scales[power.argmax(axis=0)][::50], 10 * np.log10(s2[:, ::4] + 1e-12), signal.chirp(np.linspace(0, 1, 5_000), 5, 1, 80)


def cells_in_time(frames=12, size=256):
    r = np.random.default_rng(205)
    y, x = np.mgrid[0:size, 0:size]
    at, move = r.random((25, 2)) * size, r.normal(0, 2, (25, 2))
    film = [sum(np.exp(-((y - p[0]) ** 2 + (x - p[1]) ** 2) / 40) for p in at + k * move) for k in range(frames)]
    return (np.stack(film) + r.normal(0, 0.08, (frames, size, size)),)


@program(cells_in_time)
def follow_cells(film):
    """Cells found in every picture of a film and followed by assignment."""
    smooth, tracks = ndimage.gaussian_filter(film, (0, 2, 2)), []
    for picture in smooth:
        top = (ndimage.maximum_filter(picture, 9) == picture) & (picture > 0.4)
        label, n = ndimage.label(top)
        tracks.append(np.array(ndimage.center_of_mass(picture, label, np.arange(1, n + 1))))
    moves = []
    for a, b in zip(tracks, tracks[1:]):
        far = spatial.distance.cdist(a, b)
        i, j = optimize.linear_sum_assignment(far)
        moves.append(far[i, j][far[i, j] < 15].mean())
    return np.array(moves), [len(t) for t in tracks], tracks[-1], ndimage.laplace(smooth[0]), ndimage.standard_deviation(film[0], label, np.arange(1, n + 1))


@program(lambda: (np.random.default_rng(206).random((700, 700)),))
def terrain(noise):
    """Hills from noise: smoothing, slopes, water levels, islands, thinning."""
    high = sum(ndimage.gaussian_filter(noise, s) * s for s in (2, 5, 12, 25))
    high = (high - high.min()) / np.ptp(high)
    slope = np.hypot(ndimage.sobel(high, 0), ndimage.sobel(high, 1))
    land = high > 0.5
    label, n = ndimage.label(land)
    size = ndimage.sum_labels(land, label, np.arange(1, n + 1))
    closed = ndimage.binary_fill_holes(ndimage.binary_closing(land, iterations=3))
    shore = closed ^ ndimage.binary_erosion(closed)
    far, where = ndimage.distance_transform_edt(~land, return_indices=True)
    small = ndimage.zoom(high, 0.5, order=1)
    low = ndimage.minimum_filter(high, 15)
    return slope, n, size, shore.sum(), far, where[0, ::7, ::7], small, low, ndimage.percentile_filter(high[:200, :200], 80, 7), ndimage.find_objects(label)[:5]


@program(lambda: (np.random.default_rng(207).random((256, 256, 3)),))
def lens(image):
    """A picture straightened by its map, by a matrix and shifted by parts."""
    y, x = np.mgrid[0:256, 0:256] - 128.0
    r2 = (x**2 + y**2) / 128**2
    grid = np.stack([y * (1 + 0.1 * r2) + 128, x * (1 + 0.1 * r2) + 128])
    straight = np.stack([ndimage.map_coordinates(image[:, :, k], grid, order=1, mode="nearest") for k in range(3)], axis=-1)
    fine = ndimage.map_coordinates(image[:, :, 0], grid, order=3)
    turned = ndimage.affine_transform(image[:, :, 1], [[0.9, 0.2], [-0.2, 0.9]], offset=5)
    moved = ndimage.shift(image[:, :, 2], (2.5, -3.25))
    return straight, fine, turned, moved, ndimage.rotate(image[:, :, 0], 15, reshape=False), ndimage.generic_filter(image[:40, :40, 0], np.ptp, 3)


def clinic(n=400):
    r = np.random.default_rng(208)
    age, dose = r.normal(55, 12, n), r.integers(0, 3, n)
    return age, dose, r.exponential(30 + 10 * dose), r.random(n) < 0.7, r.normal(120 + 0.4 * age - 4 * dose, 9)


@program(clinic)
def clinical_trial(age, dose, days, ended, pressure):
    """Groups compared by the usual tests, survival, intervals, power."""
    groups = [pressure[dose == k] for k in range(3)]
    tests = [stats.f_oneway(*groups), stats.kruskal(*groups), stats.levene(*groups), stats.bartlett(*groups), stats.ttest_ind(groups[0], groups[2], equal_var=False), stats.mannwhitneyu(groups[0], groups[2]), stats.shapiro(groups[0]), stats.ks_2samp(groups[0], groups[2]), stats.anderson_ksamp(groups[:2], method=stats.PermutationMethod(n_resamples=99, rng=np.random.default_rng(3)))]
    live = stats.ecdf(stats.CensoredData.right_censored(days, ~ended)).sf
    split = [stats.logrank(stats.CensoredData.right_censored(days[dose == 0], ~ended[dose == 0]), stats.CensoredData.right_censored(days[dose == 2], ~ended[dose == 2])).pvalue]
    boot = stats.bootstrap((groups[0],), np.mean, n_resamples=2_000, rng=np.random.default_rng(4), method="percentile").confidence_interval
    line = stats.linregress(age, pressure)
    return [(t.statistic, t.pvalue) for t in tests], live.probabilities, split, (boot.low, boot.high), (line.slope, line.rvalue, line.pvalue), stats.pearsonr(age, pressure).statistic, stats.spearmanr(age, pressure).statistic, stats.kendalltau(age, pressure).statistic, stats.tukey_hsd(*groups).pvalue


@program(lambda: (0,))
def tables_of_chances(_):
    """What the tables at the end of a book hold, for many distributions."""
    x, q = np.linspace(0.01, 6, 20_000), np.linspace(0.001, 0.999, 5_000)
    found = [stats.norm.cdf(x), stats.norm.ppf(q), stats.t.cdf(x, 7), stats.t.ppf(q, 7), stats.chi2.sf(x, 4), stats.chi2.ppf(q, 4), stats.f.cdf(x, 3, 20), stats.gamma.pdf(x, 2.5), stats.beta.cdf(q, 2, 5), stats.beta.ppf(q, 2, 5), stats.weibull_min.pdf(x, 1.5), stats.lognorm.cdf(x, 0.8), stats.expon.ppf(q), stats.poisson.pmf(np.arange(200), 40), stats.binom.cdf(np.arange(400), 400, 0.3), stats.nbinom.pmf(np.arange(200), 10, 0.2), stats.hypergeom.pmf(np.arange(50), 500, 60, 50), stats.uniform.cdf(x), stats.logistic.sf(x), stats.cauchy.ppf(q)]
    drawn = [d.rvs(size=20_000, random_state=np.random.default_rng(5)) for d in (stats.norm(3, 2), stats.gamma(2), stats.beta(2, 3), stats.poisson(4))]
    return found, drawn, stats.norm.interval(0.95), stats.t(5).stats("mvsk")


@program(lambda: (np.random.default_rng(209).multivariate_normal([0, 0, 1, 2], np.eye(4) + 0.4, 3_000),))
def density_map(x):
    """Densities by kernels, distances after Mahalanobis, dependence."""
    kernel = stats.gaussian_kde(x[:, :2].T)
    grid = np.mgrid[-3:3:60j, -3:3:60j]
    high = kernel(grid.reshape(2, -1)).reshape(60, 60)
    line = stats.gaussian_kde(x[:, 2])(np.linspace(-3, 5, 1_000))
    inverse = linalg.inv(np.cov(x.T))
    away = spatial.distance.cdist(x, x.mean(axis=0, keepdims=True), "mahalanobis", VI=inverse).ravel()
    odd = away > np.sqrt(stats.chi2.ppf(0.975, 4))
    ranks = stats.rankdata(x, axis=0)
    return high, line, away, odd.sum(), ranks[:100], stats.zscore(x, axis=0)[:100], stats.trim_mean(x, 0.1), stats.median_abs_deviation(x), stats.describe(x).kurtosis, stats.binned_statistic(x[:, 0], x[:, 1], "mean", 30).statistic, stats.entropy(np.histogram(x[:, 0], 40)[0] + 1)


def roads(side=160):
    r = np.random.default_rng(210)
    at = np.arange(side * side).reshape(side, side)
    a = np.concatenate([at[:, :-1].ravel(), at[:-1].ravel()])
    b = np.concatenate([at[:, 1:].ravel(), at[1:].ravel()])
    return (sparse.csr_array((r.random(a.size) + 0.1, (a, b)), shape=(side**2, side**2)),)


@program(roads)
def road_map(net):
    """Ways through a town of 25,600 crossings: shortest, spanning, flow."""
    both = net + net.T
    far, before = csgraph.dijkstra(both, indices=[0, 5_000, 20_000], return_predecessors=True)
    tree = csgraph.minimum_spanning_tree(net)
    n, part = csgraph.connected_components(tree, directed=False)
    order = csgraph.breadth_first_order(both, 0, return_predecessors=False)
    hops = csgraph.shortest_path(both, unweighted=True, indices=0)
    whole = sparse.csr_matrix((np.ceil(both.data * 100).astype(np.int32), both.indices, both.indptr), shape=both.shape)
    flow = csgraph.maximum_flow(whole, 0, 25_599).flow_value
    lap = csgraph.laplacian(both)
    return far, before[0], tree.sum(), n, part[:10], order[:100], hops, flow, lap.diagonal(), csgraph.reverse_cuthill_mckee(both.tocsr(), True)[:100]


@program(lambda: (300, 40_000))
def markov_shop(n, steps):
    """Sparse tables built, sliced, stacked, multiplied and summed."""
    r = np.random.default_rng(211)
    rows, columns, values = r.integers(0, 20_000, 600_000), r.integers(0, 4_000, 600_000), r.random(600_000)
    table = sparse.coo_array((values, (rows, columns)), shape=(20_000, 4_000)).tocsr()
    share = sparse.diags_array(1 / np.maximum(table.sum(axis=1), 1e-9)) @ table
    popular = np.argsort(-table.sum(axis=0), kind="stable")[:500]
    part = share.tocsc()[:, popular].tocsr()
    both = (part.T @ part).tocsr()
    both.setdiag(0)
    both.eliminate_zeros()
    wide = sparse.hstack([part, table[:, :100]]).tocsr()
    tall = sparse.vstack([table[:1_000], table[-1_000:]])
    return both.max(axis=1).toarray().ravel(), wide.shape, tall.nnz, (table > 0.5).sum(), table[::7].mean(axis=0), abs(table - table.multiply(2)).sum(), part.toarray()[:50], table.power(2).sum(), wide.dot(np.ones(600))[:100]


@program(lambda: (np.random.default_rng(212).random((40_000, 2)), np.random.default_rng(213).random((3_000, 3))))
def town_map(points, cloud):
    """Triangles, hulls and cells of points; which triangle holds what."""
    mesh = spatial.Delaunay(points[:8_000])
    where = mesh.find_simplex(points)
    corner = points[mesh.simplices]
    area = 0.5 * np.abs(np.cross(corner[:, 1] - corner[:, 0], np.pad(corner[:, 2] - corner[:, 0], ((0, 0), (0, 1))))[:, 2]) if corner.shape[-1] == 3 else 0.5 * np.abs((corner[:, 1, 0] - corner[:, 0, 0]) * (corner[:, 2, 1] - corner[:, 0, 1]) - (corner[:, 1, 1] - corner[:, 0, 1]) * (corner[:, 2, 0] - corner[:, 0, 0]))
    hull = spatial.ConvexHull(cloud)
    tree = spatial.cKDTree(points)
    pairs = tree.query_pairs(0.004, output_type="ndarray")
    crowd = tree.query_ball_point(points[:5_000], 0.01, return_length=True)
    far, near = tree.query(points[:5_000], k=6)
    turn = spatial.transform.Rotation.from_euler("xyz", cloud[:1_000]).apply(cloud[:1_000])
    return np.bincount(where + 1)[:50], area.sum(), hull.volume, len(pairs), crowd, far, near, turn, spatial.distance.pdist(cloud[:500]), spatial.distance.directed_hausdorff(cloud[:300], cloud[300:600])[0]


def shapes_of_mixtures(n=8_000):
    r = np.random.default_rng(214)
    return (np.concatenate([r.normal(c, 0.6, (n // 5, 6)) for c in r.normal(0, 3, (5, 6))]),)


@program(shapes_of_mixtures)
def groups_of_flowers(x):
    """Groups by k-means and by a tree of merges, and how good they are."""
    white = cluster.vq.whiten(x)
    centres, spread = cluster.vq.kmeans(white, white[::1_600].copy())
    code, far = cluster.vq.vq(white, centres)
    part = white[::8]
    gaps = spatial.distance.pdist(part)
    trees = [cluster.hierarchy.linkage(gaps, how) for how in ("single", "complete", "average", "ward")]
    labels = [cluster.hierarchy.fcluster(t, 5, "maxclust") for t in trees]
    square = spatial.distance.squareform(gaps)
    inner = np.array([square[k, labels[3] == labels[3][k]].mean() for k in range(len(part))])
    return centres, spread, code, far, labels, inner, cluster.hierarchy.cophenet(trees[3], gaps)[0], cluster.hierarchy.leaves_list(trees[2])


def spectrum_lines(n=2_000):
    r = np.random.default_rng(215)
    x = np.linspace(0, 100, n)
    truth = [(5, 20, 1.5), (3, 45, 3.0), (4, 70, 2.0)]
    return x, sum(a / (1 + ((x - c) / w) ** 2) for a, c, w in truth) + 0.02 * x + r.normal(0, 0.05, n)


@program(spectrum_lines)
def raman_lines(x, y):
    """Lines of a spectrum found, their floor by sparse systems, fitted."""
    n = len(y)
    d = sparse.diags_array([1.0, -2.0, 1.0], offsets=[0, 1, 2], shape=(n - 2, n), format="csc")
    bend, w = (1e5 * (d.T @ d)).tocsc(), np.ones(n)
    for _ in range(10):
        floor = sparse.linalg.spsolve(sparse.csc_array(sparse.diags_array(w)) + bend, w * y)
        w = np.where(y > floor, 0.01, 0.99)
    rest = signal.savgol_filter(y - floor, 21, 3)
    peaks, facts = signal.find_peaks(rest, prominence=0.5, width=5)

    def lines(x, *p):
        return sum(a / (1 + ((x - c) / w) ** 2) for a, c, w in zip(p[::3], p[1::3], p[2::3]))

    start = np.ravel([(rest[k], x[k], 2.0) for k in peaks])
    best, error = optimize.curve_fit(lines, x, y - floor, start)
    again = optimize.least_squares(lambda p: lines(x, *p) - (y - floor), start, loss="soft_l1")
    return peaks, facts["prominences"], best, np.sqrt(np.diag(error)), again.x, integrate.simpson(rest, x=x), integrate.cumulative_trapezoid(rest, x)[::20]


@program(lambda: (np.random.default_rng(216).normal(0.0004, 0.01, (1_000, 12)) + np.random.default_rng(217).normal(0, 0.006, (1_000, 1)),))
def best_portfolio(change):
    """Shares weighed under limits by SLSQP, and roots of prices."""
    mean, spread = change.mean(axis=0) * 252, np.cov(change.T) * 252
    even, found = np.full(12, 1 / 12), []
    for wish in np.linspace(mean.min() * 0.5 + mean.max() * 0.5, mean.max() * 0.95, 8):
        limits = [{"type": "eq", "fun": lambda w: w.sum() - 1}, {"type": "eq", "fun": lambda w, wish=wish: w @ mean - wish}]
        found.append(optimize.minimize(lambda w: w @ spread @ w, even, method="SLSQP", bounds=[(0, 1)] * 12, constraints=limits).fun)
    strike = np.linspace(80, 120, 60)

    def price(s, k):
        a = (np.log(100 / k) + 0.5 * s * s) / s
        return 100 * special.ndtr(a) - k * special.ndtr(a - s)

    paid = price(0.25, strike)
    implied = [optimize.brentq(lambda s, k=k, p=p: price(s, k) - p, 0.01, 2) for k, p in zip(strike, paid)]
    return np.array(found), np.array(implied), optimize.newton(lambda s: price(s, strike) - paid, np.full(60, 0.3)), optimize.linprog(-mean, A_ub=np.eye(12), b_ub=np.full(12, 0.25), A_eq=np.ones((1, 12)), b_eq=[1]).fun


@program(lambda: (np.linspace(0, 20, 2_001),))
def pendulums(t):
    """Swinging, bouncing and stiff systems; one by the user's function."""

    def double(t, y):
        a, b, u, v = y
        d = b - a
        m = 2 - np.cos(d) ** 2
        return [u, v, (u * u * np.sin(d) * np.cos(d) + 9.81 * np.sin(b) * np.cos(d) + v * v * np.sin(d) - 2 * 9.81 * np.sin(a)) / m, (-v * v * np.sin(d) * np.cos(d) + 2 * (9.81 * np.sin(a) * np.cos(d) - u * u * np.sin(d) - 9.81 * np.sin(b))) / m]

    swing = integrate.solve_ivp(double, (0, 20), [2.0, 2.5, 0, 0], t_eval=t, rtol=1e-8)
    fall = lambda t, y: [y[1], -9.81]
    ground = lambda t, y: y[0]
    ground.terminal, ground.direction = True, -1
    first = integrate.solve_ivp(fall, (0, 10), [10.0, 0], events=ground, rtol=1e-9)
    stiff = integrate.solve_ivp(lambda t, y: [-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2, 3e7 * y[1] ** 2], (0, 1e4), [1.0, 0, 0], method="BDF")
    damped = signal.lsim(signal.lti([1], [1, 0.4, 4]), np.sin(t), t)[1]
    return swing.y, first.t_events[0], stiff.y[:, -1], damped, signal.step(signal.lti([4], [1, 0.4, 4]), T=t[:500])[1]


@program(lambda: (120, 400))
def quantum_well(n, steps):
    """Levels of a particle by sparse and banded matrices, and its motion."""
    x = np.linspace(-6, 6, 1_500)
    h = x[1] - x[0]
    well = 0.5 * x**2 + 0.1 * x**4
    values, vectors = linalg.eigh_tridiagonal(1 / h**2 + well, np.full(1_499, -0.5 / h**2), select="i", select_range=(0, 9))
    psi = np.exp(-((x - 1) ** 2) + 2j * x)
    psi /= np.sqrt(integrate.simpson(np.abs(psi) ** 2, x=x))
    k = 2 * np.pi * fft.fftfreq(x.size, h)
    half, turn, means = np.exp(-0.005j * well), np.exp(-0.005j * k**2), []
    for _ in range(steps):
        psi = half * fft.ifft(turn * fft.fft(half * psi))
        means.append((np.abs(psi) ** 2 * x).sum() * h)
    a = np.zeros((3, 1_500), complex)
    a[0, 1:] = a[2, :-1] = -0.25j * 0.01 / h**2
    a[1] = 1 + 0.5j * 0.01 * (1 / h**2 + well)
    for _ in range(100):
        psi = linalg.solve_banded((1, 1), a, psi)
    grid = np.linspace(-1, 1, 400)
    return values, np.abs(vectors[:, :3]), np.array(means), np.abs(psi) ** 2, special.eval_hermite(5, grid), special.jv(2, 20 * grid), special.sph_harm_y(3, 2, np.arccos(grid), 0.5)


@program(lambda: (np.sort(np.random.default_rng(218).random(3_000)) * 50, np.random.default_rng(219).normal(0, 0.1, 3_000)))
def curves_through_points(x, noise):
    """The same points joined by every kind of curve."""
    y = np.sin(x) + noise
    fine = np.linspace(x[0], x[-1], 50_000)
    kinds = [interpolate.interp1d(x, y, kind=k)(fine) for k in ("linear", "nearest", "cubic")]
    smooth = interpolate.UnivariateSpline(x, y, s=30)
    pieces = interpolate.CubicSpline(x[::10], y[::10])
    return kinds, interpolate.PchipInterpolator(x, y)(fine), interpolate.Akima1DInterpolator(x, y)(fine), smooth(fine), smooth.integral(0, 40), pieces(fine, 1), pieces.roots()[:20], interpolate.make_interp_spline(x, y, k=3)(fine), interpolate.make_smoothing_spline(x, y, lam=0.01)(fine[::10]), interpolate.splev(fine, interpolate.splrep(x, y, s=30), der=1), interpolate.barycentric_interpolate(x[::200], y[::200], fine[:100])


@program(lambda: (np.random.default_rng(220).normal(size=(200, 150)) + np.arange(150) / 20, np.random.default_rng(221).integers(0, 3, 200)))
def protein_levels(x, kind):
    """150 levels in three kinds of samples: tests for all, corrected."""
    groups = [x[kind == k] for k in range(3)]
    t, p = stats.ttest_ind(groups[0], groups[1], axis=0)
    f, q = stats.f_oneway(*groups, axis=0)
    fair = stats.false_discovery_control(p)
    u = stats.mannwhitneyu(groups[0], groups[1], axis=0).pvalue
    w = stats.wilcoxon(x[:100], x[100:], axis=0).pvalue
    h = np.array([stats.kruskal(*[g[:, k] for g in groups]).statistic for k in range(150)])
    normal = np.array([stats.shapiro(x[:, k]).pvalue for k in range(150)])
    rho = stats.spearmanr(x).statistic
    order = cluster.hierarchy.leaves_list(cluster.hierarchy.linkage(x.T, "average", metric="correlation"))
    return t, f, q, fair, u, w, h, normal, rho, order, stats.combine_pvalues(p).statistic, stats.sem(x), stats.variation(x), stats.gmean(np.abs(x))


@program(lambda: (np.random.default_rng(222).random((64, 64, 64)),))
def fluid(noise):
    """Pressure of a flow in a box by three-dimensional spectra."""
    v = np.stack([ndimage.gaussian_filter(np.roll(noise, k * 7, k), 2, mode="wrap") - 0.5 for k in range(3)])
    k = fft.fftfreq(64) * 2 * np.pi
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    size = kx**2 + ky**2 + kz**2
    size[0, 0, 0] = 1
    for _ in range(3):
        hat = fft.fftn(v, axes=(1, 2, 3))
        flow = (kx * hat[0] + ky * hat[1] + kz * hat[2]) / size
        hat = np.stack([hat[0] - kx * flow, hat[1] - ky * flow, hat[2] - kz * flow]) * np.exp(-0.05 * size)
        v = fft.ifftn(hat, axes=(1, 2, 3)).real
    power = np.bincount((np.sqrt(size) * 10).astype(int).ravel(), (np.abs(hat) ** 2).sum(axis=0).ravel())
    return v[:, ::4, ::4, ::4], power, fft.rfftn(v[0])[:4, :4, :4], fft.dctn(noise[:32], type=2, norm="ortho")[0], fft.next_fast_len(1_021)


@program(lambda: (np.random.default_rng(223).random((500, 40)), np.random.default_rng(224).random((3_000, 40))))
def every_distance(few, many):
    """Distances of many kinds between rows, and the closest by each."""
    found = {}
    for how in ("euclidean", "sqeuclidean", "cityblock", "cosine", "correlation", "chebyshev", "canberra", "braycurtis", "minkowski", "jensenshannon"):
        far = spatial.distance.cdist(few, many, how)
        found[how] = far.argmin(axis=1), far.min(axis=1), far.mean()
    bits = many > 0.7
    for how in ("hamming", "jaccard", "dice", "yule"):
        found[how] = spatial.distance.pdist(bits[:400], how).mean()
    return found, spatial.distance_matrix(few[:100], many[:200]).sum(), special.softmax(-spatial.distance.cdist(few, many) ** 2, axis=1).max(axis=1), special.logsumexp(-many, axis=1)

"""What people write with scipy: the well-known examples and everyday jobs, on
made-up data of a realistic size."""
import numpy as np
from scipy import cluster, fft, integrate, interpolate, ndimage, optimize, signal, spatial, stats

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


if __name__ == "__main__":
    main("turbosci,turbonum")

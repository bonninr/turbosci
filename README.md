# turbosci

[![Wheels](https://github.com/bonninr/turbosci/actions/workflows/wheels.yml/badge.svg)](https://github.com/bonninr/turbosci/actions/workflows/wheels.yml) [![Release](https://img.shields.io/github/v/release/bonninr/turbosci)](https://github.com/bonninr/turbosci/releases) [![BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

turbosci runs scipy on all cores. Programs stay as they are, and results are the same bit for bit; for macOS see [Processors](#processors).

| Measured on 12 cores | Against scipy |
|---|---|
| 33 whole programs, geometric mean | **4.54x** |
| 58 single functions, geometric mean | **26.65x** |

Conditions and every single figure are under [Speed](#speed).

## Install

```
pip install --find-links https://github.com/bonninr/turbosci/releases/expanded_assets/v0.1.0 \
    --find-links https://github.com/bonninr/turbonum/releases/expanded_assets/v0.1.0 \
    turbosci==0.1.0 turbonum==0.1.0
```

Wheels for Python 3.12 to 3.15 on Linux (x86-64, ARM64), Windows (x86-64, ARM64) and macOS (Intel, Apple silicon). Needs scipy 1.18 and [turbonum](https://github.com/bonninr/turbonum). From source, with a C++20 compiler: `pip install git+https://github.com/bonninr/turbosci`, after the same for turbonum.

## Use

```python
import turbosci
turbosci.install()

import turbonum
turbonum.install()  # numpy as well; the programs below were timed with both
```

## What is faster

- **Special functions**: `erf`, `erfc`, `ndtr`, `ndtri`, `expit`, `gammaln`, `psi` and `j0` four numbers at a time; `gammainc` and the others in `turbosci.SPECIAL` on all cores.
- **Image filters**: gaussian, uniform, minimum, maximum, median, percentile, sobel and laplace filters, `correlate` and `convolve` of `scipy.ndimage`.
- **Image interpolation**: `zoom`, `rotate`, `shift`, `affine_transform`, `map_coordinates` and `spline_filter`.
- **Morphology**: grey morphology, binary morphology with one or more iterations, `binary_fill_holes` and `distance_transform_edt`.
- **Regions**: `label`, `find_objects`, `sum_labels`, `mean` and `center_of_mass`.
- **Distances**: `cdist` and `pdist` with the metrics in `turbosci.METRICS`.
- **Clusters**: `linkage` with the methods single, complete, average, weighted and ward.
- **Neighbours**: `query`, `query_ball_point`, `count_neighbors` and `query_pairs` of `KDTree` and `cKDTree`, in the plane and in space from a grid of cells, elsewhere on all cores when `workers` is not given.
- **Triangulations**: `Delaunay.find_simplex`, the transforms of its simplices, `LinearNDInterpolator` and `griddata`.
- **Sparse matrices**: products with vectors and matrices, sums, differences, transposes and conversions; `svds` and `cg` of matrices of `float64`.
- **Graphs**: `connected_components` and `dijkstra` for directed graphs, of sparse matrices.
- **Assignments**: `linear_sum_assignment`.
- **Signals**: `lfilter`, `filtfilt`, `sosfilt`, `sosfiltfilt`, `upfirdn`, `resample_poly` and `decimate` over channels; `lfilter` of one long line without feedback (`a` a single number); `find_peaks`, `medfilt`, `medfilt2d` and `savgol_filter`.
- **Periodograms**: `lombscargle`.
- **Fourier transforms**: `fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft` and their versions over several axes, of single long signals, a few channels or many, `hilbert` and `fftconvolve`; `dctn`, `idctn`, `dstn` and `idstn` when `workers` is not given.
- **Spectra**: `welch`, `csd`, `coherence`, `spectrogram`, `stft` and `ShortTimeFFT` of real signals.
- **Moments**: `skew`, `kurtosis` and `moment` along an axis.
- **Statistics**: `rankdata`, `mannwhitneyu`, `wilcoxon` and `kruskal` over rows; `gaussian_kde`, its logarithm in one and two dimensions; the resampling of `bootstrap`; the p-values of `ks_2samp` and `kstest` for large samples; `tukey_hsd` and `studentized_range`; `pearsonr`, `linregress`, `kruskal` and `f_oneway` of single lines.
- **Distributions**: `pdf`, `cdf`, `sf` and their logarithms of `t` from 200,000 places on; `pdf`, `logpdf`, `cdf` and `sf` of `norm`, `expon`, `halfnorm`, `gumbel_l` and `triang` from a million on.
- **Sums of exponentials**: `logsumexp` and `softmax`.
- **Areas**: `simpson` of a line of samples.
- **Minimizers**: `differential_evolution` with the strategy `best1bin`, apart from the function itself, and `rosen`.
- **Differential equations**: `solve_ivp` with `RK45`, `RK23` and `DOP853`, apart from the function itself.
- **Fits**: `curve_fit` and `leastsq` without bounds or derivatives, apart from the function itself.
- **Interpolators**: linear `interp1d`, `NearestNDInterpolator`, linear `RegularGridInterpolator` from three dimensions on, and `RBFInterpolator` with `neighbors`.
- **Splines**: `make_smoothing_spline`.

## Speed

Speed-up over scipy 1.18.1 on an AMD Ryzen 9 5900X (12 cores, 24 threads, AVX2), milliseconds, median of 3 rounds of the cases in `bench/bench.py`:

<details>
<summary>All 58 cases</summary>

| Case | scipy | turbosci | Faster |
|---|---|---|---|
| median_filter | 238.81 | 1.20 | 199.48x |
| medfilt | 238.52 | 1.22 | 195.27x |
| medfilt2d | 217.90 | 1.16 | 188.02x |
| mannwhitneyu, rows | 205.26 | 2.27 | 90.35x |
| maximum_filter | 39.45 | 0.51 | 77.47x |
| interp1d | 50.45 | 0.68 | 73.90x |
| wilcoxon, rows | 216.04 | 3.05 | 70.83x |
| zoom | 203.46 | 2.96 | 68.62x |
| sosfiltfilt, channels | 35.29 | 0.55 | 64.20x |
| rankdata, rows | 173.37 | 2.78 | 62.30x |
| affine_transform, order 1 | 65.16 | 1.05 | 62.20x |
| kruskal, rows | 204.39 | 3.41 | 59.87x |
| shift | 148.66 | 2.49 | 59.70x |
| RegularGridInterpolator 3-D | 20.99 | 0.42 | 49.88x |
| correlate 5x5 | 35.61 | 0.82 | 43.53x |
| binary_erosion | 24.03 | 0.57 | 41.79x |
| sosfilt, channels | 15.16 | 0.38 | 39.67x |
| lfilter, channels | 14.22 | 0.38 | 37.26x |
| KDTree.query | 153.78 | 4.41 | 34.85x |
| rotate | 216.56 | 7.27 | 29.77x |
| maximum_filter, footprint | 15.56 | 0.56 | 27.83x |
| grey_dilation, structure | 17.46 | 0.66 | 26.49x |
| rfft, rows | 13.78 | 0.53 | 26.07x |
| map_coordinates | 107.09 | 4.14 | 25.84x |
| psi | 9.36 | 0.37 | 25.02x |
| spline_filter | 26.36 | 1.07 | 24.74x |
| cdist euclidean | 43.78 | 1.93 | 22.71x |
| j0 | 5.68 | 0.26 | 21.70x |
| decimate, channels | 33.91 | 1.58 | 21.50x |
| cdist cosine | 33.39 | 1.57 | 21.31x |
| gaussian_filter | 23.66 | 1.11 | 21.26x |
| cdist correlation | 34.81 | 1.66 | 21.01x |
| fft, rows | 13.33 | 0.66 | 20.12x |
| gaussian_kde | 222.77 | 11.08 | 20.10x |
| gaussian_kde, 2-D | 238.33 | 11.87 | 20.08x |
| binary_opening 5x5 | 76.90 | 3.91 | 19.64x |
| fft, columns | 14.68 | 0.77 | 19.01x |
| pdist euclidean | 28.97 | 1.53 | 18.97x |
| ndtr | 4.24 | 0.22 | 18.89x |
| NearestNDInterpolator | 55.25 | 2.99 | 18.48x |
| gammaln | 14.34 | 0.78 | 18.47x |
| resample_poly, channels | 35.32 | 1.96 | 18.02x |
| hilbert, channels | 26.43 | 1.48 | 17.85x |
| uniform_filter | 15.85 | 0.92 | 17.23x |
| pdist cityblock | 22.32 | 1.33 | 16.79x |
| sobel | 10.54 | 0.63 | 16.71x |
| fftconvolve, channels | 29.77 | 1.78 | 16.70x |
| pdist cosine | 21.47 | 1.31 | 16.41x |
| KDTree.query_ball_point | 377.76 | 24.58 | 15.37x |
| erf | 5.43 | 0.39 | 13.74x |
| expit | 5.77 | 0.43 | 13.30x |
| rfft2 | 13.66 | 1.15 | 11.87x |
| ndtri | 12.13 | 1.03 | 11.83x |
| gammainc | 76.99 | 8.19 | 9.40x |
| savgol_filter | 10.82 | 1.67 | 6.48x |
| fft2 | 28.96 | 4.62 | 6.27x |
| irfft, rows | 48.78 | 7.96 | 6.13x |
| fftconvolve, images | 66.10 | 13.80 | 4.79x |
| geometric mean of 58 cases | | | **26.65x** |

</details>

All 33 programs of `bench/programs.py`, on an AMD Ryzen 9 3900X (12 cores, 24 threads, AVX2) with Linux, with turbonum installed as well, median of 3 rounds; the results of both are compared bit for bit:

<details>
<summary>All 33 programs</summary>

| Program | scipy ms | turbosci ms | Faster |
|---|---|---|---|
| weather_map | 117.7 | 3.8 | 31.39x |
| smooth_curves | 1377.4 | 47.7 | 28.90x |
| nearest_shops | 344.6 | 12.0 | 28.82x |
| body_scan | 1306.0 | 48.6 | 26.87x |
| count_cells | 1187.8 | 45.1 | 26.36x |
| photo_repair | 366.1 | 20.6 | 17.77x |
| touching_coins | 235.9 | 18.5 | 12.72x |
| bearing_fault | 465.0 | 46.1 | 10.08x |
| star_light | 2140.2 | 306.1 | 6.99x |
| ab_test | 804.6 | 115.9 | 6.94x |
| dense_places | 469.0 | 68.3 | 6.87x |
| heartbeat | 49.2 | 9.6 | 5.11x |
| audio | 226.3 | 46.2 | 4.90x |
| rivers_and_rain | 341.4 | 73.7 | 4.63x |
| radio | 105.2 | 24.6 | 4.28x |
| find_a_picture | 92.8 | 24.0 | 3.87x |
| similar_articles | 629.4 | 180.0 | 3.50x |
| survey_answers | 165.2 | 49.5 | 3.34x |
| fit_a_curve | 50.7 | 15.9 | 3.19x |
| lorenz | 170.5 | 59.7 | 2.86x |
| rank_the_web | 295.3 | 107.1 | 2.76x |
| jpeg | 49.4 | 19.9 | 2.48x |
| integrals | 117.0 | 47.4 | 2.47x |
| brain_waves | 77.9 | 37.7 | 2.07x |
| customer_groups | 67.5 | 33.1 | 2.04x |
| which_distribution | 146.5 | 79.8 | 1.84x |
| epidemic | 22.8 | 14.1 | 1.62x |
| chromatogram | 41.9 | 26.3 | 1.59x |
| who_does_what | 34.9 | 22.1 | 1.58x |
| minimize_functions | 118.8 | 76.0 | 1.56x |
| probability_of_words | 103.3 | 71.3 | 1.45x |
| heat_equation | 478.0 | 351.4 | 1.36x |
| matrices | 116.2 | 116.7 | 1.00x |
| geometric mean | | | **4.54x** |

</details>

Eleven of them on the processor of the first table, with an earlier version, over made-up data of a realistic size, with turbonum installed as well: the median of 5 rounds, and one run in a new process (`python bench/programs.py --rounds 5`, and with `--first`):

<details>
<summary>Eleven programs, with the first run</summary>

| Program | scipy ms | turbosci ms | Faster | First run |
|---|---|---|---|---|
| weather map: interpolation, smoothing | 110.9 | 2.8 | 39.37x | 11.15x |
| nearest shops | 360.6 | 14.0 | 25.79x | 17.20x |
| cells under a microscope: threshold, labels, sizes | 883.6 | 38.5 | 22.97x | 11.90x |
| photo: noise, sharpness, edges, rotation | 357.2 | 18.8 | 18.96x | 11.32x |
| vibration records: envelope spectra | 431.1 | 41.3 | 10.43x | 7.35x |
| A/B test: ranks, bootstrap | 843.2 | 104.6 | 8.06x | 5.21x |
| audio: filters, resampling, spectrogram, echo | 198.5 | 32.6 | 6.08x | 5.23x |
| curve_fit | 53.8 | 14.6 | 3.69x | 3.73x |
| Lorenz system, solve_ivp | 163.6 | 56.1 | 2.92x | 2.92x |
| hierarchical clusters | 67.5 | 27.0 | 2.50x | 2.51x |
| ECG: filters, beats, spectrum | 53.5 | 23.6 | 2.26x | 3.31x |
| geometric mean | | | **8.35x** | **6.14x** |

</details>

The machine of this table runs slower for some 50 ms after work on all cores, plain Python as well. The ECG program takes 10 ms to 34 ms there: between 1.6x and 5.3x from process to process.

On an Intel Core i3-3220 (2012: 2 cores, 4 threads, SSE4.2 without AVX2) the 58 single cases reach **3.83x**. Highest: `mannwhitneyu` of rows 17.0x, `medfilt` 16.9x. Lowest: `savgol_filter` 1.29x, `pdist` cosine 1.49x, `cdist` cosine and correlation 1.85x.

## How it works

scipy's own code computes many of the values; each thread gets a part of the input that does not depend on the rest. For the others `csrc` has loops with scipy's arithmetic in scipy's order, on several rows or numbers at once:

- the filters, interpolation and morphology of `scipy.ndimage`;
- `cdist` and `pdist`: `euclidean`, `sqeuclidean`, `cityblock`, `cosine` and `correlation` of finite numbers;
- `gaussian_kde`, linear `interp1d`, linear `RegularGridInterpolator` of `float64` values on 3 to 6 axes;
- `lfilter` along the last axis, `sosfilt`, `upfirdn`, and ranks with their sums;
- labels, distances to the background, clusters, least squares and the draws of `bootstrap`;
- eight special functions, for processors with AVX2 and FMA and glibc 2.29 or later;
- nearest neighbours and neighbours within a distance for points on two or three axes; pairs of points within a distance on up to eight axes;
- sparse matrices, graphs, assignments, walks through triangulations, smoothing splines and the integrals of the studentized range.

Each of these loops is compared with scipy before its first use. Where a compiler made scipy round in another way, scipy's code runs instead. On macOS with Intel processors, the sign bit of a NaN may differ from scipy's; the numbers are the same. `NOTICE` names the works whose formulas the loops follow.

The parts:

- **Special functions**: `exp`, `log`, `sin` and `cos` are computed with some 60 bits and taken where their rounding is beyond doubt; elsewhere the C library answers. Numbers outside of the usual range go to scipy's loop.
- **Neighbours**: points and queries are sorted by cells. A query goes to scipy's tree where a rounding could decide which points it returns, or in what order.
- **Fourier transforms**: in double precision, lengths with no factor above 11 (5 for some real ones) have loops here that work on two or four lines at once; a line of more than 10,000 numbers is worked on as a table, whose rows and columns are shared among the threads. Everything else goes to scipy, with the lines shared in multiples of 16, which keeps the groups that share a vector register. `fftconvolve`, `hilbert` and `irfft` take a few hundred rows at a time through all of their steps, so that spectra stay in the cache.
- **Clusters**: the distances are a full matrix, so that those of one cluster are in a row; the rows of others learn of a new cluster when they are read next. This takes twice the memory of the distances.
- **Differential equations**: numpy still does the sums over the stages; the steps around them and around the function run without the interpreter.
- **Triangulations**: where a walk from simplex to simplex ends may depend on where it began. Each thread starts with a guess; the start of its part is walked again from where the part before ended, until both walks meet.
- **Studentized range**: the points of the outer integral are worked out side by side, for all values asked for at once.
- **Smoothing splines**: the bands of all matrices are kept from one candidate to the next. LAPACK, called from scipy's own library, solves the systems.
- **Fits**: sums over all equations are taken for several columns of the Jacobian at once.
- **Rank tests**: sums of ranks are whole or half numbers, exact in any order.
- **Filters along one axis** are split along another, so running sums start where scipy starts them.
- **Filters with a footprint** take the rows around a part that it reaches; `wrap` borders run in one piece.
- **Affine transforms** add up offset, row and column in this order, so each row runs with an offset of its own. `zoom` and `shift` are split where the shifted row numbers are exact.
- **Large results** are written past the caches.
- **Threads** take the next part when they are done with one, so that a late thread does not hold up the others.

On tiny inputs the checks take 0.2 to 13 µs per call; `cg` of 300 unknowns takes 33 µs more than in scipy and `svds` 0.1 to 0.2 ms more; `welch` of 100 numbers takes 17 µs more than in scipy and `csd` of 2,000 numbers 78 µs more.

What goes to scipy as it is:

- the logarithm of `gaussian_kde` from three dimensions on: its triangular solve gives other last bits for other point counts;
- LAPACK's work on dense matrices, SuperLU, ARPACK, HiGHS and Qhull;
- sparse matrices of other types than `float64`, for most operations; strong components, and `dijkstra` with predecessors;
- `mahalanobis` and `seuclidean`: their parameters come from all rows;
- special functions while a thread asks for warnings or errors with `special.errstate`, which scipy keeps per thread;
- a call in which a part raises or warns: it runs again in one piece.

turbosci uses private parts of scipy (`ndimage._nd_image`, `fft._duccfft`, `stats._stats_py._rankdata` and others), so each scipy minor release needs a test run. The supported range is in `pyproject.toml`.

## Processors

| Processor | Loops | State |
|---|---|---|
| x86-64 with AVX2 | AVX2, chosen when the module loads | tested |
| x86-64 with SSE4.2 | SSE4, chosen when the module loads; not on Windows | tested |
| x86-64 | SSE2 | tested |
| ARM64 | NEON | results tested, speed not measured |
| ARM64 | NEON for the special functions, with `TURBOSCI_SIMD=neon` | experimental, off by default |

`TURBOSCI_SIMD=basic` keeps to the loops for SSE2. `CMakePresets.json` has builds for one processor: `sse4`, `pi5`, `pi4` and `pi3`. `TURBO_THREADS` sets the number of threads.

On some platforms scipy's own code does more of the work, on threads where it can. The figures above are from Linux on x86-64.

| Platform | Computed by scipy |
|---|---|
| Windows | special functions, Fourier transforms, spectra and convolutions by them, moments, least squares, studentized range, `bootstrap` draws |
| ARM64 | cosine and sine transforms over several axes, pairs of points of two trees, distances with a `sampling` |
| x86-64 with AVX-512 | moments |
| macOS | filters without feedback of one line |
| macOS on Intel | `RBFInterpolator` with `neighbors` |

On macOS scipy takes its matrix products from the BLAS of the system, whose last bits depend on where the numbers lie in memory. On Intel processors scipy's own `pearsonr`, `linregress`, `f_oneway`, `make_smoothing_spline` without `lam` and steps of ODE solvers change in their last digits from call to call, and `RBFInterpolator` by more where its system is nearly singular; those of turbosci do so in the same way.

## Test

```
pip install git+https://github.com/bonninr/turbonum .[test]
python -m pytest
```

## Roadmap

- `convolve2d` and Fourier transforms of arrays with more than two axes.
- Moments and t-tests over rows with `axis`.

Same family: [turbopan](https://github.com/bonninr/turbopan) for pandas, [turbonum](https://github.com/bonninr/turbonum) for numpy, [turbosk](https://github.com/bonninr/turbosk) for scikit-learn.

## Licence

BSD 3-Clause, the licence of scipy itself: see `LICENSE`. `NOTICE` names the works whose formulas and order of operations the code follows, with their licences.

turbosci is an independent project, not affiliated with or endorsed by the scipy project.

# turbosci

Runs scipy on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbosci
turbosci.install()
```

Status: draft. Tested on Linux x64 with Python 3.13 and scipy 1.18. Needs turbonum 0.2.0 or later, and a C++20 compiler to build.

## What is faster

- **Special functions**: `erf`, `erfc`, `ndtr`, `ndtri`, `expit`, `gammaln`, `psi` and `j0` four numbers at a time; `gammainc` and the others in `turbosci.SPECIAL` on all cores.
- **Image filters**: gaussian, uniform, minimum, maximum, median, percentile, sobel and laplace filters, `correlate` and `convolve` of `scipy.ndimage`.
- **Image interpolation**: `zoom`, `rotate`, `shift`, `affine_transform`, `map_coordinates` and `spline_filter`.
- **Morphology**: grey morphology, binary morphology with one or more iterations, `binary_fill_holes` and `distance_transform_edt`.
- **Regions**: `label`, `find_objects`, `sum_labels`, `mean` and `center_of_mass`.
- **Distances**: `cdist` and `pdist` with the metrics in `turbosci.METRICS`.
- **Clusters**: `linkage` with the methods single, complete, average, weighted and ward.
- **Neighbours**: `query` and `query_ball_point` of `KDTree` and `cKDTree`, in the plane and in space from a grid of cells, elsewhere on all cores when `workers` is not given.
- **Signals**: `lfilter`, `filtfilt`, `sosfilt`, `sosfiltfilt`, `upfirdn`, `resample_poly` and `decimate` over channels; `find_peaks`, `medfilt`, `medfilt2d` and `savgol_filter`.
- **Fourier transforms**: `fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft` and their versions over several axes, of single long signals, a few channels or many, `hilbert` and `fftconvolve`.
- **Spectra**: `welch`, `csd`, `coherence`, `spectrogram`, `stft` and `ShortTimeFFT` of real signals.
- **Moments**: `skew`, `kurtosis` and `moment` along an axis.
- **Statistics**: `rankdata`, `mannwhitneyu`, `wilcoxon` and `kruskal` over rows; `gaussian_kde`, its logarithm in one and two dimensions; the resampling of `bootstrap`; the p-values of `ks_2samp` and `kstest` for large samples.
- **Differential equations**: `solve_ivp` with `RK45`, `RK23` and `DOP853`, apart from the function itself.
- **Fits**: `curve_fit` and `leastsq` without bounds or derivatives, apart from the function itself.
- **Interpolators**: linear `interp1d`, `NearestNDInterpolator`, and linear `RegularGridInterpolator` from three dimensions on.

Speed-up over scipy 1.18.1 on an AMD Ryzen 9 3900X (12 cores, 24 threads, AVX2), milliseconds, median of 3 rounds of the cases in `bench/bench.py`:

| Case | scipy | turbosci | Faster |
|---|---|---|---|
| median_filter | 236.92 | 0.84 | 280.89x |
| medfilt | 237.69 | 0.89 | 267.97x |
| medfilt2d | 181.49 | 0.92 | 197.60x |
| mannwhitneyu, rows | 179.57 | 1.49 | 120.75x |
| RegularGridInterpolator 3-D | 23.43 | 0.33 | 71.13x |
| maximum_filter | 34.64 | 0.49 | 70.17x |
| wilcoxon, rows | 191.86 | 2.78 | 68.95x |
| affine_transform, order 1 | 70.20 | 1.08 | 65.01x |
| shift | 135.67 | 2.13 | 63.80x |
| zoom | 184.19 | 2.99 | 61.61x |
| kruskal, rows | 177.23 | 3.07 | 57.75x |
| rankdata, rows | 144.85 | 2.65 | 54.73x |
| sosfiltfilt, channels | 32.76 | 0.61 | 54.01x |
| correlate 5x5 | 32.49 | 0.70 | 46.58x |
| interp1d | 41.20 | 0.92 | 44.69x |
| psi | 8.24 | 0.21 | 38.52x |
| gaussian_kde, 2-D | 272.25 | 7.34 | 37.07x |
| KDTree.query | 148.46 | 4.18 | 35.50x |
| grey_dilation, structure | 18.76 | 0.55 | 34.01x |
| gaussian_kde | 256.51 | 7.70 | 33.31x |
| rotate | 204.09 | 6.17 | 33.09x |
| gaussian_filter | 25.03 | 0.79 | 31.63x |
| j0 | 4.77 | 0.15 | 31.27x |
| decimate, channels | 37.25 | 1.37 | 27.11x |
| cdist euclidean | 36.55 | 1.41 | 25.88x |
| maximum_filter, footprint | 13.53 | 0.53 | 25.71x |
| ndtr | 3.50 | 0.14 | 24.77x |
| sosfilt, channels | 11.96 | 0.50 | 24.06x |
| gammaln | 13.17 | 0.55 | 23.98x |
| sobel | 11.69 | 0.50 | 23.25x |
| binary_erosion | 24.75 | 1.11 | 22.30x |
| cdist cosine | 28.37 | 1.34 | 21.24x |
| lfilter, channels | 10.42 | 0.49 | 21.21x |
| binary_opening 5x5 | 72.98 | 3.72 | 19.64x |
| expit | 5.31 | 0.28 | 18.85x |
| resample_poly, channels | 34.51 | 1.84 | 18.78x |
| spline_filter | 24.42 | 1.31 | 18.68x |
| cdist correlation | 29.20 | 1.58 | 18.54x |
| pdist euclidean | 25.10 | 1.39 | 18.12x |
| ndtri | 11.51 | 0.64 | 17.98x |
| NearestNDInterpolator | 51.75 | 3.17 | 16.32x |
| erf | 4.98 | 0.31 | 16.14x |
| map_coordinates | 139.37 | 8.71 | 15.99x |
| pdist cityblock | 19.63 | 1.27 | 15.43x |
| pdist cosine | 19.13 | 1.30 | 14.72x |
| KDTree.query_ball_point | 355.12 | 27.33 | 12.99x |
| gammainc | 78.30 | 6.41 | 12.21x |
| fft, rows | 8.68 | 0.76 | 11.45x |
| rfft, rows | 5.94 | 0.59 | 10.11x |
| uniform_filter | 13.01 | 1.35 | 9.62x |
| savgol_filter | 12.57 | 1.48 | 8.50x |
| rfft2 | 12.61 | 1.71 | 7.36x |
| irfft, rows | 51.81 | 7.24 | 7.15x |
| fft, columns | 10.24 | 1.74 | 5.89x |
| hilbert, channels | 27.15 | 5.55 | 4.89x |
| fftconvolve, images | 77.78 | 18.45 | 4.22x |
| fft2 | 31.49 | 7.84 | 4.02x |
| fftconvolve, channels | 36.88 | 10.44 | 3.53x |
| geometric mean of 58 cases | | | **24.74x** |

On an Intel Core i3-3220 (2012: 2 cores, 4 threads, SSE4.2 without AVX2) the same 58 cases reach **3.83x**. Highest: `mannwhitneyu` of rows 17.0x, `medfilt` 16.9x. Lowest: `savgol_filter` 1.29x, `pdist` cosine 1.49x, `cdist` cosine and correlation 1.85x.

## How it works

scipy's own code computes many of the values; each thread gets a part of the input that does not depend on the rest. For the others `csrc` has loops with scipy's arithmetic in scipy's order, on several rows or numbers at once:

- the filters, interpolation and morphology of `scipy.ndimage`;
- `cdist` and `pdist`: `euclidean`, `sqeuclidean`, `cityblock`, `cosine` and `correlation` of finite numbers;
- `gaussian_kde`, linear `interp1d`, linear `RegularGridInterpolator` of `float64` values on 3 to 6 axes;
- `lfilter` along the last axis, `sosfilt`, `upfirdn`, and ranks with their sums;
- labels, distances to the background, clusters, least squares and the draws of `bootstrap`;
- eight special functions, for processors with AVX2 and FMA and glibc 2.29 or later;
- nearest neighbours and neighbours within a distance for points on two or three axes.

Each of these loops is compared with scipy before its first use. Where a compiler made scipy round in another way, scipy's code runs instead. On macOS with Intel processors, the sign bit of a NaN may differ from scipy's; the numbers are the same. `NOTICE` names the works whose formulas the loops follow.

The parts:

- **Special functions**: `exp`, `log`, `sin` and `cos` are computed with some 60 bits and taken where their rounding is beyond doubt; elsewhere the C library answers. Numbers outside of the usual range go to scipy's loop.
- **Neighbours**: points and queries are sorted by cells. A query goes to scipy's tree where a rounding could decide which points it returns, or in what order.
- **Fourier transforms**: in double precision, lengths with no factor above 11 (5 for some real ones) have loops here that work on two or four lines at once; a line of more than 10,000 numbers is worked on as a table, whose rows and columns are shared among the threads. Everything else goes to scipy, with the lines shared in multiples of 16, which keeps the groups that share a vector register. `fftconvolve`, `hilbert` and `irfft` take a few hundred rows at a time through all of their steps, so that spectra stay in the cache.
- **Clusters**: the distances are a full matrix, so that those of one cluster are in a row; the rows of others learn of a new cluster when they are read next. This takes twice the memory of the distances.
- **Differential equations**: numpy still does the sums over the stages; the steps around them and around the function run without the interpreter.
- **Fits**: sums over all equations are taken for several columns of the Jacobian at once.
- **Rank tests**: sums of ranks are whole or half numbers, exact in any order.
- **Filters along one axis** are split along another, so running sums start where scipy starts them.
- **Filters with a footprint** take the rows around a part that it reaches; `wrap` borders run in one piece.
- **Affine transforms** add up offset, row and column in this order, so each row runs with an offset of its own. `zoom` and `shift` are split where the shifted row numbers are exact.
- **Large results** are written past the caches.
- **Threads** take the next part when they are done with one, so that a late thread does not hold up the others.

What goes to scipy as it is:

- the logarithm of `gaussian_kde` from three dimensions on: its triangular solve gives other last bits for other point counts;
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
| ARM64 | NEON | written, untested |
| ARM64 | NEON for the special functions, with `TURBOSCI_SIMD=neon` | written, untested, off by default |

`TURBOSCI_SIMD=basic` keeps to the loops for SSE2. `CMakePresets.json` has builds for one processor: `sse4`, `pi5`, `pi4` and `pi3`. `TURBO_THREADS` sets the number of threads.

## Test

```
pip install <path to turbonum> .[test]
python -m pytest
```

## Roadmap

- `convolve2d` and Fourier transforms of arrays with more than two axes.
- Moments and t-tests over rows with `axis`.

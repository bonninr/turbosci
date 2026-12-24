# turbosci

Runs scipy on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbosci
turbosci.install()
```

Status: draft. Tested on Linux x64 with Python 3.13 and scipy 1.18. Needs turbonum, and a C++20 compiler to build.

## What is faster

- **Special functions**: `erf`, `gammaln`, `expit`, `ndtr`, `gammainc` and others (`turbosci.SPECIAL`).
- **Image filters**: gaussian, uniform, minimum, maximum, median, percentile, sobel and laplace filters, `correlate` and `convolve` of `scipy.ndimage`.
- **Image interpolation**: `zoom`, `rotate`, `shift`, `affine_transform`, `map_coordinates` and `spline_filter`.
- **Morphology**: grey morphology, and binary morphology in single passes.
- **Distances**: `cdist` and `pdist` with the metrics in `turbosci.METRICS`; `KDTree.query` and `query_ball_point` when `workers` is not given.
- **Signals**: `lfilter`, `filtfilt`, `sosfilt`, `sosfiltfilt`, `upfirdn`, `resample_poly` and `decimate` over channels; `medfilt`, `medfilt2d` and `savgol_filter`.
- **Fourier transforms**: `fft`, `ifft`, `rfft`, `irfft`, `hfft` and `ihfft` of matrices, `fft2` and `rfft2`, and what is built on them (`hilbert`, `fftconvolve`).
- **Statistics**: `rankdata`, `mannwhitneyu`, `wilcoxon` and `kruskal` over rows; `gaussian_kde`, its logarithm in one and two dimensions.
- **Interpolators**: linear `interp1d`, `NearestNDInterpolator`, and linear `RegularGridInterpolator` from three dimensions on.

Speed-up over scipy 1.18.1 on 4 cores with 8 threads, AVX2 (`python bench/bench.py`):

| Case | Faster |
|---|---|
| RegularGridInterpolator 3-D | 20.26x |
| cdist euclidean | 7.94x |
| pdist cityblock | 7.50x |
| pdist euclidean | 6.85x |
| gaussian_kde | 6.60x |
| gaussian_kde, 2-D | 6.55x |
| cdist cosine | 6.04x |
| cdist correlation | 5.72x |
| median_filter | 5.71x |
| medfilt | 5.70x |
| medfilt2d | 5.65x |
| gammaln | 5.39x |
| gammainc | 5.10x |
| expit | 5.04x |
| KDTree.query | 4.99x |
| pdist cosine | 4.92x |
| resample_poly, channels | 4.92x |
| map_coordinates | 4.79x |
| ndtri | 4.77x |
| spline_filter | 4.71x |
| interp1d | 4.57x |
| shift | 4.46x |
| zoom | 4.28x |
| NearestNDInterpolator | 4.26x |
| erf | 4.23x |
| psi | 4.16x |
| ndtr | 4.13x |
| maximum_filter | 4.13x |
| j0 | 3.87x |
| rankdata, rows | 3.87x |
| affine_transform, order 1 | 3.60x |
| binary_opening 5x5 | 3.56x |
| irfft, rows | 3.55x |
| rotate | 3.52x |
| correlate 5x5 | 3.52x |
| gaussian_filter | 3.45x |
| decimate, channels | 3.41x |
| uniform_filter | 3.33x |
| binary_erosion | 3.30x |
| rfft, rows | 3.22x |
| rfft2 | 3.20x |
| sosfiltfilt, channels | 3.18x |
| lfilter, channels | 3.13x |
| grey_dilation, structure | 3.09x |
| fft, rows | 3.06x |
| fft, columns | 3.06x |
| fft2 | 3.01x |
| maximum_filter, footprint | 2.84x |
| sosfilt, channels | 2.83x |
| KDTree.query_ball_point | 2.78x |
| fftconvolve, images | 2.76x |
| sobel | 2.63x |
| hilbert, channels | 2.56x |
| savgol_filter | 2.54x |
| mannwhitneyu, rows | 2.52x |
| kruskal, rows | 2.51x |
| fftconvolve, channels | 2.41x |
| wilcoxon, rows | 2.29x |
| geometric mean of 58 cases | **4.05x** |

## How it works

scipy's own code computes most values; each thread gets a part of the input that does not depend on the rest.

Some functions keep the interpreter lock or work on one pair of rows at a time. `csrc/kernels.cpp` has loops for them, with scipy's arithmetic in scipy's order, on eight rows at once where that helps:

- `cdist` and `pdist`: `euclidean`, `sqeuclidean`, `cityblock`, `cosine` and `correlation` of finite numbers.
- `gaussian_kde`, linear `RegularGridInterpolator` of `float64` values on 3 to 6 axes, `lfilter` along the last axis and `sosfilt`.

Each of these loops is compared with scipy before its first use. Where a compiler made scipy round in another way, scipy's code runs instead.

The parts:

- Filters along one axis are split along another, so running sums start where scipy starts them.
- Filters with a footprint take the rows around a part that it reaches; `wrap` borders run in one piece.
- An affine transform adds up offset, row and column in this order, so each row runs with an offset of its own. `zoom` and `shift` are split where the shifted row numbers are exact.
- `pdist` with other metrics runs `cdist` on blocks of rows and keeps the part above the diagonal.
- Fourier transforms are split at multiples of 16 lines, which keeps the groups that share a vector register.
- Threads take the next part when they are done with one, so that a late thread does not hold up the others.
- The logarithm of `gaussian_kde` from three dimensions on goes to scipy: its triangular solve gives other last bits for other point counts.
- `special.errstate` is kept per thread in scipy, so special functions run in one piece while a thread asks for warnings or errors.
- `mahalanobis` and `seuclidean` go to scipy: their parameters come from all rows.
- When a part raises or warns, the call runs again in one piece.

turbosci uses private parts of scipy (`ndimage._nd_image`, `fft._duccfft`, `stats._stats_py._rankdata` and others), so each scipy minor release needs a test run. The supported range is in `pyproject.toml`.

## Test

```
pip install <path to turbonum> .[test]
python -m pytest
```

## Roadmap

- `convolve2d` and Fourier transforms of arrays with more than two axes.
- Moments and t-tests over rows with `axis`.

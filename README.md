# turbosci

Runs scipy on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbosci
turbosci.install()
```

Status: draft. Tested on Windows x64 with Python 3.13 and scipy 1.18. Needs turbonum.

## What is faster

- **Special functions**: `erf`, `gammaln`, `expit`, `ndtr`, `gammainc` and others (`turbosci.SPECIAL`).
- **Image filters**: gaussian, uniform, minimum, maximum, median, percentile, sobel and laplace filters, `correlate` and `convolve` of `scipy.ndimage`.
- **Image interpolation**: `zoom`, `rotate`, `shift`, `affine_transform`, `map_coordinates` and `spline_filter`.
- **Morphology**: grey morphology, and binary morphology in single passes.
- **Distances**: `cdist` and `pdist` with the metrics in `turbosci.METRICS`; `KDTree.query` and `query_ball_point` when `workers` is not given.
- **Signals**: `lfilter`, `filtfilt`, `sosfilt`, `sosfiltfilt`, `upfirdn`, `resample_poly` and `decimate` over channels; `medfilt`, `medfilt2d` and `savgol_filter`.
- **Fourier transforms**: `fft`, `ifft`, `rfft`, `irfft`, `hfft` and `ihfft` of matrices, `fft2` and `rfft2`, and what is built on them (`hilbert`, `fftconvolve`).
- **Statistics**: `rankdata`, `mannwhitneyu`, `wilcoxon` and `kruskal` over rows; `gaussian_kde` in one and two dimensions.
- **Interpolators**: linear `interp1d`, `NearestNDInterpolator`, and linear `RegularGridInterpolator` from three dimensions on.

Speed-up over scipy 1.18.1, 8 cores that also ran other programs (`python bench/bench.py`):

| Case | Faster |
|---|---|
| KDTree.query | 6.79x |
| map_coordinates | 5.09x |
| medfilt | 4.36x |
| rotate | 4.33x |
| gaussian_kde, 2-D | 4.32x |
| gammainc | 4.02x |
| affine_transform, order 1 | 3.88x |
| shift | 3.56x |
| zoom | 3.53x |
| resample_poly, channels | 3.53x |
| medfilt2d | 3.50x |
| median_filter | 3.44x |
| RegularGridInterpolator, 3-D | 3.31x |
| KDTree.query_ball_point | 3.09x |
| cdist euclidean | 2.97x |
| maximum_filter | 2.94x |
| gaussian_filter | 2.75x |
| binary_opening 5x5 | 2.65x |
| spline_filter | 2.62x |
| savgol_filter | 2.55x |
| NearestNDInterpolator | 2.51x |
| rankdata, rows | 2.48x |
| correlate 5x5 | 2.48x |
| rfft2 | 2.08x |
| hilbert, channels | 2.02x |
| mannwhitneyu, rows | 1.97x |
| pdist euclidean | 1.76x |
| fft, rows | 1.71x |
| wilcoxon, rows | 1.55x |
| sosfiltfilt, channels | 1.54x |
| fft2 | 1.41x |
| fftconvolve, images | 1.37x |
| lfilter, channels | 1.25x |
| fftconvolve, channels | 1.23x |
| geometric mean of 58 cases | **2.46x** |

## How it works

scipy's own code computes every value; each thread gets a part of the input that does not depend on the rest.

- Filters along one axis are split along another, so running sums start where scipy starts them.
- Filters with a footprint take the rows around a part that it reaches; `wrap` borders run in one piece.
- An affine transform adds up offset, row and column in this order, so each row runs with an offset of its own. `zoom` and `shift` are split where the shifted row numbers are exact.
- `pdist` runs `cdist` on blocks of rows and keeps the part above the diagonal.
- Fourier transforms are split at multiples of 16 lines, which keeps the groups that share a vector register.
- `gaussian_kde` from three dimensions on goes to scipy: its triangular solve gives other last bits for other point counts.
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

# turbosci

Runs scipy on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbosci
turbosci.install()
```

Status: draft. Tested on Windows x64 with Python 3.13 and scipy 1.18. Needs turbonum.

## What is faster

- **Special functions**: `erf`, `gammaln`, `expit`, `ndtr`, `gammainc` and others (`turbosci.SPECIAL`).
- **Image filters**: gaussian, uniform, minimum, maximum, median, percentile, sobel and laplace filters of `scipy.ndimage`.
- **Distances**: `cdist` with the metrics in `turbosci.METRICS`.
- **Signals**: `lfilter`, `filtfilt`, `sosfilt` and `sosfiltfilt` over channels.
- **Ranks**: `stats.rankdata` over rows.

Speed-up over scipy 1.18.1, 8 cores (`python bench/bench.py`):

| Case | Faster |
|---|---|
| median_filter | 3.85x |
| rankdata, rows | 3.24x |
| cdist euclidean | 3.15x |
| cdist cosine | 3.01x |
| cdist correlation | 2.74x |
| maximum_filter | 2.20x |
| sosfiltfilt, channels | 1.90x |
| lfilter, channels | 1.85x |
| sobel | 1.85x |
| sosfilt, channels | 1.66x |
| uniform_filter | 1.43x |
| geometric mean of 20 cases | **2.56x** |

## How it works

scipy's own code computes every value; each thread gets a part of the input that does not depend on the rest.

- Filters along one axis are split along another, so running sums start where scipy starts them.
- Rank filters take the rows around a part that the footprint reaches; `wrap` borders run in one piece.
- `special.errstate` is kept per thread in scipy, so special functions run in one piece while a thread asks for warnings or errors.
- `mahalanobis` and `seuclidean` go to scipy: their parameters come from all rows.
- When a part raises or warns, the call runs again in one piece.

turbosci uses private parts of scipy (`ndimage._filters`), so each scipy minor release needs a test run. The supported range is in `pyproject.toml`.

## Test

```
pip install <path to turbonum> .[test]
python -m pytest
```

## Roadmap

- `pdist`, splines, `ndimage` interpolation (`zoom`, `rotate`, `map_coordinates`).
- `KDTree` queries on all cores by default.
- Statistics over rows with `axis`.

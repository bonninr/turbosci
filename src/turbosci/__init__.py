"""turbosci: scipy on all cores, with the same results.

    import turbosci
    turbosci.install()

Programs stay as they are. Each thread runs scipy's own code, or a loop that
does the same arithmetic, on a part of the input that does not depend on the
other parts, so the values are the same bit for bit. Small inputs and everything
not listed in `install` go to scipy untouched.
"""
from __future__ import annotations

import turbonum
from turbonum import set_threads, split, threads

from . import cluster, distance, distributions, image, interpolate, ode, optimize, regions, segments, signal, sparse, special, stats
from ._common import undo as _undo
from .distance import METRICS
from .special import SPECIAL

__version__ = "0.1.0"
__all__ = ["METRICS", "SPECIAL", "install", "installed", "set_threads", "threads", "uninstall"]


def install() -> None:
    """Speeds up scipy in this process.

    special: the functions in SPECIAL, logsumexp, softmax. ndimage: filters,
    interpolation, morphology, labels. spatial: cdist and pdist with the metrics
    in METRICS, queries and pairs of KDTree, find_simplex of Delaunay. signal:
    lfilter, filtfilt, sosfilt, sosfiltfilt, upfirdn and resample_poly over
    channels, medfilt, medfilt2d, hilbert, fftconvolve, spectra, lombscargle.
    fft: transforms, dctn and its relatives. sparse: products, sums and
    conversions of float64 matrices, svds, cg, connected_components, dijkstra.
    stats: rankdata and the rank tests over rows, gaussian_kde, tukey_hsd,
    pearsonr, densities and distribution functions at many places. optimize:
    curve_fit, linear_sum_assignment, differential_evolution. integrate:
    solve_ivp, simpson. interpolate: linear interp1d, NearestNDInterpolator,
    LinearNDInterpolator, RBFInterpolator with neighbors, make_smoothing_spline,
    linear RegularGridInterpolator from three dimensions on."""
    if _undo:
        return
    # The numpy steps in between, unless the program did this itself.
    if not turbonum.installed():
        turbonum.install()
        _undo.append(turbonum.uninstall)
    try:
        for module in (special, image, regions, cluster, distance, signal, segments, stats, distributions, interpolate, ode, optimize, sparse):
            module.install()
    except BaseException:
        uninstall()
        raise


def uninstall() -> None:
    while _undo:
        _undo.pop()()


def installed() -> bool:
    return bool(_undo)

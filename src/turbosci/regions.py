"""Regions of an image: opening and filling them, their numbers, the distance
to the outside and the sums over each."""
from __future__ import annotations

import numpy as np
import scipy.ndimage
import scipy.ndimage._measurements as _measurements
import scipy.ndimage._morphology as _morphology

from . import _core
from ._common import patch, plain, trusted

# Points for our own loops, and those worth the comparison before the first use.
MIN_POINTS = 1 << 10
WORTH = 1 << 16
# So many passes over the whole image; scipy keeps a list of what changed.
MOST_PASSES = 12


def _set(x):
    """Where x is not zero, or None if it is not for us."""
    if not plain(x) or not x.ndim or x.size < MIN_POINTS or not x.flags.c_contiguous:
        return None
    return x if x.dtype == bool else x != 0


def _numbered(original):
    def own(input, structure):
        made = np.empty(input.shape, np.int32)
        count = _core.label(input, structure, made)
        return None if count < 0 else (made, count)

    def agrees():
        r = np.random.default_rng(0)
        for shape in ((60, 70), (9, 12, 70)):
            for connected in range(1, len(shape) + 1):
                x, structure = r.random(shape) < 0.4, _morphology.generate_binary_structure(len(shape), connected)
                found, count = own(x, structure)
                expected, wanted = original(x, structure)
                if count != wanted or found.dtype != expected.dtype or not np.array_equal(found, expected):
                    return False
        return True

    def wrapper(input, structure=None, output=None):
        if output is None and type(input) is np.ndarray and (structure is None or type(structure) in (np.ndarray, list)):
            x = _set(input)
            if x is not None and trusted("label", agrees, x.size, WORTH):
                if structure is None:
                    structure = _morphology.generate_binary_structure(x.ndim, 1)
                try:
                    found = own(x, np.asarray(structure, dtype=bool).copy())
                except (TypeError, ValueError):
                    found = None
                if found is not None:
                    return found
        return original(input, structure, output)

    return wrapper


def _over_and_over(original):
    """Erosion, or dilation with `invert`, more than once."""

    def own(input, structure, iterations, mask, border, invert):
        made, spare = (np.empty(input.shape, bool) for _ in range(2))
        origins = [0] * input.ndim
        changed = _core.image_erosion(input, structure, mask, made, border, origins, bool(invert))
        if changed is None:
            return None
        if iterations < 1:
            # Nothing is left to do but to go on within the regions of the mask.
            if not changed:
                return made
            if mask is None:
                made[...] = bool(invert)
                return made if made.size else None
            return made if _core.fill_regions(mask, structure, made, bool(invert)) else None
        for _ in range(iterations - 1):
            if not changed:
                break
            changed = _core.image_erosion(made, structure, mask, spare, border, origins, bool(invert))
            if changed is None:
                return None
            made, spare = spare, made
        return made

    def fits(structure, d):
        """Three points along each axis, all of the middle ones among them."""
        return structure.shape == (3,) * d and all(structure[(1,) * k + (slice(None),) + (1,) * (d - 1 - k)].all() for k in range(d))

    def agrees():
        r = np.random.default_rng(0)
        for shape in ((40, 70), (8, 9, 40)):
            for connected in (1, len(shape)):
                structure = _morphology.generate_binary_structure(len(shape), connected)
                for share in (0.1, 0.9):
                    x, among = r.random(shape) < share, r.random(shape) < 0.6
                    for iterations in (2, 3, -1):
                        for mask in (None, among):
                            for border in (0, 1):
                                for invert in (0, 1):
                                    found = own(x, structure, iterations, mask, border, invert)
                                    expected = original(x, structure, iterations, mask, None, border, 0, invert, False, None)
                                    if found is None or not np.array_equal(found, expected):
                                        return False
        return True

    def wrapper(input, structure, iterations, mask, output, border_value, origin, invert, brute_force, axes):
        if type(iterations) is int and iterations != 1 and iterations <= MOST_PASSES and output is None and type(input) is np.ndarray and input.ndim:
            straight = type(origin) is int and origin == 0 or type(origin) is list and not any(origin)
            if straight and not brute_force and (axes is None or type(axes) is tuple and axes == tuple(range(input.ndim))) and type(border_value) in (int, bool):
                x = _set(input)
                if structure is None:
                    structure = _morphology.generate_binary_structure(input.ndim, 1)
                if x is not None and type(structure) is np.ndarray and structure.dtype == bool and fits(structure, x.ndim):
                    among = mask
                    if type(mask) is np.ndarray and mask.shape == x.shape:
                        among = _set(mask)
                    structure = np.ascontiguousarray(structure)
                    if (mask is None or type(among) is np.ndarray) and (iterations > 1 or np.array_equal(structure, structure[(slice(None, None, -1),) * x.ndim])):
                        if trusted("erosion", agrees, x.size, WORTH):
                            found = own(x, structure, iterations, among, int(bool(border_value)), invert)
                            if found is not None:
                                return found
        return original(input, structure, iterations, mask, output, border_value, origin, invert, brute_force, axes)

    return wrapper


def _distances(original):
    def own(x, scale, distances, indices):
        """The distance, the places of the nearest points, or both."""
        far = np.empty(x.shape) if distances else None
        if not indices and scale is None:
            if _core.far_from_unset(x, far):
                return far
        near = np.empty((x.ndim, *x.shape), np.int32)
        scale = [] if scale is None else scale
        if not _core.nearest_unset(x, scale, near) or distances and not _core.distance_to(near, scale, far):
            return None
        return (far, near) if distances and indices else near if indices else far

    def agrees():
        r = np.random.default_rng(0)
        for shape in ((300,), (30, 41), (7, 9, 20)):
            for share in (0.5, 0.97, 1.0):
                x = r.random(shape) < share
                for scale in (None, [0.7, 1.9, 0.31][: len(shape)]):
                    expected = original(x, scale, True, True)
                    far, near = own(x, scale, True, True)
                    if far.tobytes() != expected[0].tobytes() or near.tobytes() != expected[1].tobytes() or own(x, scale, True, False).tobytes() != far.tobytes():
                        return False
        return True

    def wrapper(input, sampling=None, return_distances=True, return_indices=False, distances=None, indices=None):
        if distances is None and indices is None and type(return_distances) is bool and type(return_indices) is bool and (return_distances or return_indices):
            x = _set(input) if type(input) is np.ndarray else None
            scale = sampling
            if type(sampling) in (int, float):
                scale = [float(sampling)] * (x.ndim if x is not None else 1)
            elif type(sampling) in (tuple, list) and all(type(s) in (int, float) for s in sampling):
                scale = [float(s) for s in sampling]
            if x is not None and (scale is None or type(scale) is list and len(scale) == x.ndim and all(1e-50 < s < 1e50 for s in scale)):
                if trusted("distances", agrees, x.size, WORTH):
                    found = own(x, scale, return_distances, return_indices)
                    if found is not None:
                        return found
        return original(input, sampling, return_distances, return_indices, distances, indices)

    return wrapper


def _sums(input, labels, index, places=False):
    """Counts and sums of the regions that index names, as _stats gives them;
    with `places` a list of sums, the others of input times place. Or None."""
    if not plain(input) or type(labels) is not np.ndarray or input.size < MIN_POINTS or input.shape != labels.shape:
        return None
    if labels.dtype.char not in "ilq" or not input.flags.c_contiguous or not labels.flags.c_contiguous or np.isscalar(index):
        return None
    try:
        index = np.asanyarray(index, np.int_).copy()
    except Exception:
        return None  # scipy tells
    found = _core.label_sums(input, labels, bool((index == 0).any()), places)
    if found is None:
        return None
    counts, sums = found
    known = (index >= 0) & (index < counts.size)
    index[~known] = 0
    counts = counts[index]
    counts[~known] = 0
    made = []
    for row in sums:
        row = row[index]
        row[~known] = 0
        made.append(row)
    return counts, made if places else made[0]


def _agree(original) -> bool:
    r = np.random.default_rng(0)
    labels, index = r.integers(0, 9, (40, 50)), [3, 0, 11, 8, -2, 3]
    for x in (r.normal(size=labels.shape), r.integers(0, 99, labels.shape), labels > 3):
        if any(a.tobytes() != b.tobytes() for a, b in zip(_sums(x, labels, index), original(x, labels, index))):
            return False
    return True


def _stats(original):
    def wrapper(input, labels=None, index=None, centered=False):
        if not centered and labels is not None and index is not None and type(input) is np.ndarray and trusted("sums", lambda: _agree(original), input.size, WORTH):
            found = _sums(input, labels, index)
            if found is not None:
                return found
        return original(input, labels, index, centered)

    return wrapper


def _centres(original):
    def agrees():
        r = np.random.default_rng(0)
        for shape in ((40, 50), (6, 7, 50)):
            labels, x, index = r.integers(0, 9, shape), r.normal(size=shape), [3, 0, 1, 8, 3]
            if np.array(original(x, labels, index)).tobytes() != np.array(own(x, labels, index)).tobytes():
                return False
        return True

    def own(input, labels, index):
        found = _sums(input, labels, index, True)
        if found is None:
            return None
        normalizer, *sums = found[1]
        return [tuple(v) for v in np.array([row / normalizer for row in sums]).T]

    def wrapper(input, labels=None, index=None):
        if labels is not None and index is not None and type(input) is np.ndarray and input.ndim < 8 and np.ndim(index) == 1:
            if trusted("centres", agrees, input.size, WORTH):
                found = own(input, labels, index)
                if found is not None:
                    return found
        return original(input, labels, index)

    return wrapper


def _boxes(original):
    def wrapper(input, max_label=0):
        if type(input) is np.ndarray and input.size >= MIN_POINTS and input.dtype.char in "ilq" and input.flags.c_contiguous and type(max_label) is int:
            found = _core.boxes(input, max_label if max_label > 0 else int(input.max()))
            if found is not None:
                return found
        return original(input, max_label)

    return wrapper


def install():
    for module, name, make in (
        (_measurements, "label", _numbered),
        (_measurements, "center_of_mass", _centres),
        (_measurements, "find_objects", _boxes),
        (_morphology, "distance_transform_edt", _distances),
    ):
        patch(module, name, make)
        patch(scipy.ndimage, name, make)
    patch(_measurements, "_stats", _stats)
    patch(_morphology, "_binary_erosion", _over_and_over)

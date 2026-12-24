"""What the modules share: the patches in place and what counts as plain."""
from __future__ import annotations

import functools

import numpy as np
from turbonum import split

MIN_ITEMS = 1 << 16

undo: list = []


def plain(x) -> bool:
    return type(x) is np.ndarray and x.dtype.kind in "biuf" and x.dtype.isnative


def patch(module, name, make):
    original = getattr(module, name)
    put(module, name, functools.wraps(original)(make(original)))


def put(module, name, replacement):
    original = getattr(module, name)
    setattr(module, name, replacement)
    undo.append(lambda: setattr(module, name, original))


class Module:
    """Stands for a C module inside one of scipy's own modules. What a
    subclass does not define is the original."""

    def __init__(self, original):
        self._original = original

    def __getattr__(self, name):
        return getattr(self._original, name)


def other_axis(x, axis, least=MIN_ITEMS):
    """The longest axis of a plain array but `axis`; None if not worth it."""
    if not plain(x) or x.ndim < 2 or x.size < least or type(axis) is not int or not -x.ndim <= axis < x.ndim:
        return None
    return max((i for i in range(x.ndim) if i != axis % x.ndim), key=lambda i: x.shape[i])


def join(parts, axis):
    """np.concatenate of parts in C order, large ones on threads: most of its
    time goes to memory touched for the first time."""
    if not all(p.flags.c_contiguous for p in parts) or sum(p.nbytes for p in parts) < 1 << 21:
        return np.concatenate(parts, axis=axis)
    ends = np.cumsum([p.shape[axis] for p in parts]).tolist()
    shape = parts[0].shape
    made = np.empty((*shape[:axis], ends[-1], *shape[axis + 1 :]), dtype=parts[0].dtype)

    def put(k, _):
        made[(slice(None),) * axis + (slice(ends[k] - parts[k].shape[axis], ends[k]),)] = parts[k]

    if split.pieces(put, [(k, k + 1) for k in range(len(parts))]) is None:
        return np.concatenate(parts, axis=axis)
    return made

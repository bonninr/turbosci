"""What the modules share: the patches in place and what counts as plain."""
from __future__ import annotations

import functools
import platform
import sys
import threading

import numpy as np
from turbonum import split, threads

from . import _core

# Elsewhere compilers may round a * b + c once in one loop of scipy and twice in
# another, so that a sample says little about other shapes.
X86 = platform.machine().lower() in ("x86_64", "amd64")
# Items worth a thread.
MIN_ITEMS = 1 << 16
# Items of a block that stays in the cache of one core.
BLOCK_ITEMS = 1 << 16
# Parts for each thread.
PARTS = 4

undo: list = []


def plain(x) -> bool:
    return type(x) is np.ndarray and x.dtype.kind in "biuf" and x.dtype.isnative


def patch(module, name, make):
    original = getattr(module, name)
    put(module, name, functools.wraps(original)(make(original)))


def put(module, name, replacement):
    """A replacement in a module; there it may also hide a builtin."""
    known, original = hasattr(module, name), getattr(module, name, None)
    setattr(module, name, replacement)
    undo.append(lambda: setattr(module, name, original) if known else delattr(module, name))


class Module:
    """Stands for a C module inside one of scipy's own modules. What a
    subclass does not define is the original."""

    def __init__(self, original):
        self._original = original
        # Found at once, without a call of __getattr__.
        self.__dict__.update((name, value) for name, value in vars(original).items() if not name.startswith("__") and not hasattr(type(self), name))

    def __getattr__(self, name):
        return getattr(self._original, name)


def other_axis(x, axis, least=MIN_ITEMS):
    """The longest axis of a plain array but `axis`; None if not worth it."""
    if type(x) is not np.ndarray or x.ndim < 2 or x.size < least or not plain(x) or type(axis) is not int or not -x.ndim <= axis < x.ndim:
        return None
    return max((i for i in range(x.ndim) if i != axis % x.ndim), key=lambda i: x.shape[i])


def share(job, ranges, most=None):
    """split.pieces for more ranges than threads: a thread takes the next one
    when it is done, so one that gets its core late does not hold up the rest."""
    todo = iter(ranges)

    def work(*_):
        for lo, hi in todo:
            job(lo, hi)

    return split.pieces(work, split.bounds(len(ranges), most))


def spread(job, n, step=1, most=None, parts=PARTS):
    """job(lo, hi) over n rows on threads, in ranges of whole steps, `parts`
    of them for each thread or as many as there are. None if left undone."""
    if most == 0:
        return None
    steps = max(1, n // step)
    count = min(steps, parts * min(threads(), most or n)) if parts else steps
    cuts = [steps * t // count * step for t in range(count)] + [n]
    return share(job, list(zip(cuts, cuts[1:])), most)


def spread_onto(job, input, output, n, step=1, most=None):
    """spread for a job that writes to output. Where that is the input, there
    is no second try after an error: it is raised."""
    errors = []

    def noted(lo, hi):
        try:
            job(lo, hi)
        except Exception as error:
            errors.append(error)
            raise

    done = spread(noted, n, step, most)
    if errors and np.may_share_memory(input, output):
        raise errors[0]
    return done


def rows(function, x, axis, least=1):
    """split.rows for a function that keeps the shape: a block of at least
    `least` rows at a time, so that results are still in the cache when they
    go to their place."""
    n = x.shape[axis]
    step = max(least, 2, BLOCK_ITEMS * n // x.size)
    head, lock, made = (slice(None),) * axis, threading.Lock(), []

    def job(lo, hi):
        place = (*head, slice(lo, hi))
        part = function(x[place])
        with lock:
            if not made:
                made.append(np.empty_like(part, shape=(*part.shape[:axis], n, *part.shape[axis + 1 :])))
        if part.shape != made[0][place].shape or part.dtype != made[0].dtype:
            raise ValueError("not a function of rows")
        made[0][place] = part

    done = spread(job, n, min(step, max(1, n // threads())), x.size // MIN_ITEMS, parts=None)
    return None if done is None else made[0]


def filled(shape, x, dtype=None):
    """x in an array of a shape, with zeros where that is larger; or None."""
    made = np.empty(shape, x.dtype if dtype is None else dtype)
    return made if _core.fill(made, x) else None


def in_order(x) -> bool:
    """Whether a copy of x has its axes in C order."""
    return type(x) is np.ndarray and all(a >= b > 0 for a, b in zip(x.strides, (*x.strides[1:], x.itemsize)))


# Whether a comparison waits until it pays; tests have it at once.
PATIENT = True
# Never ours on Windows, whose compiler takes other powers and logarithms into
# vectors: too rare a difference for a comparison to find.
_LEFT = {"moments", "least squares", "studentized True", "studentized False"} if sys.platform == "win32" else set()
_trusted: dict[str, bool] = {}
_seen: dict[str, int] = {}


def trusted(name, same, size=0, least=0) -> bool:
    """Whether a loop of our own gives scipy's bits on this machine: same()
    compares them once. Compilers for other processors may round a * b + c
    once where ours rounds twice.

    That takes a while, so it waits until calls with `least` items have been
    seen, `size` of them in this one: scipy does the work until then."""
    if name in _LEFT:
        return False
    known = _trusted.get(name)
    if known is None:
        if least and PATIENT:
            _seen[name] = _seen.get(name, 0) + size
            if _seen[name] < least:
                return False
        try:
            known = bool(same())
        except Exception:
            known = False
        _trusted[name] = known
    return known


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

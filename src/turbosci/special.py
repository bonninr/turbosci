"""The ufuncs of scipy.special."""
from __future__ import annotations

import threading

import scipy.special
import scipy.special._ufuncs as _ufuncs
from turbonum import parallelize, restore

from . import _core
from ._common import patch, put, undo

SPECIAL = {
    **dict.fromkeys(
        """erf erfc erfinv erfcinv gammaln loggamma gamma psi expit logit log_expit ndtr ndtri log_ndtr j0 j1 y0 y1
        i0 i0e i1 i1e k0 k1 betaln beta xlogy xlog1py entr rel_entr""".split(),
        1 << 13,
    ),
    **dict.fromkeys("gammainc gammaincc gammaincinv betainc betaincinv jv kv".split(), 1 << 11),
}


class _Special:
    """The ufuncs. How they report errors (special.errstate) is kept per
    thread, so while a thread asks for warnings or exceptions they run as
    scipy made them."""

    def __init__(self):
        self.lock = threading.Lock()
        self.strict: set[int] = set()

    def start(self):
        for name, grain in SPECIAL.items():
            ufunc = getattr(scipy.special, name)
            _core.special_start(ufunc)
            parallelize(ufunc, grain)

    def stop(self):
        for name in SPECIAL:
            restore(getattr(scipy.special, name))
            _core.special_stop(getattr(scipy.special, name))

    def watch(self, original):
        def seterr(**kwargs):
            before = original(**kwargs)
            self.look()
            return before

        return seterr

    def look(self):
        actions = scipy.special.geterr()
        strict = any(action != "ignore" for kind, action in actions.items() if kind != "memory")
        with self.lock:
            had = bool(self.strict)
            (self.strict.add if strict else self.strict.discard)(threading.get_ident())
            if bool(self.strict) != had:
                self.stop() if self.strict else self.start()


def install():
    special = _Special()
    special.start()
    undo.append(special.stop)
    patch(_ufuncs, "seterr", special.watch)
    put(scipy.special, "seterr", _ufuncs.seterr)
    special.look()

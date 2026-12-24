// Loops for ufuncs of scipy.special, several numbers at a time.
#pragma once

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace turbosci {

// out[i] = f(x[i]) for i < n, but for the places written to `open`, whose
// number is returned: scipy answers there. `out` is apart from x.
using SpecialLoop = int (*)(const double* x, int n, double* out, int* open);

void add_special(py::module_& m);

}  // namespace turbosci

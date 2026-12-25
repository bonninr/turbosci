#pragma once

#include <cstdint>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace turbosci {

void add_steps(py::module_& m);

// Of one line of n complex numbers: 1 ... twice - 1 times 2, those from `none`
// on 0; and a *= b, false where this processor cannot do it as asked.
void one_sided_line(double* line, std::int64_t n, std::int64_t twice, std::int64_t none);
bool product_line(double* a, const double* b, std::int64_t n, bool fused);
bool may_fuse();  // whether the processor has loops that round once

}  // namespace turbosci

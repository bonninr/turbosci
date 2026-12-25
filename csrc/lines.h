#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace turbosci {

void add_filters(py::module_& m);
void add_lines(py::module_& m);
void add_moments(py::module_& m);

}  // namespace turbosci

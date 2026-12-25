#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace turbosci {

void add_filters(py::module_& m);
void add_lines(py::module_& m);
void add_moments(py::module_& m);
void add_regions(py::module_& m);
void add_resample(py::module_& m);
void add_tree(py::module_& m);
void add_ode(py::module_& m);
void add_fit(py::module_& m);
void add_smirnov(py::module_& m);
void add_smooth(py::module_& m);
void add_sparse(py::module_& m);
void add_graph(py::module_& m);
void add_mesh(py::module_& m);
void add_pairs(py::module_& m);
void add_studentized(py::module_& m);
void add_assign(py::module_& m);
void add_rbf(py::module_& m);
void add_exponents(py::module_& m);

}  // namespace turbosci

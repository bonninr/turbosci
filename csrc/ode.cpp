// Steps of explicit Runge-Kutta methods for a function in Python, as in
// scipy.integrate: the sums of products stay numpy's dot, for its bits, and
// what is around them runs without the interpreter.
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "lines.h"

namespace turbosci {
namespace {

using py::handle;
using py::object;

object checked(PyObject* made) {
  if (!made) throw py::error_already_set();
  return py::reinterpret_steal<object>(made);
}
object get(handle from, handle name) { return checked(PyObject_GetAttr(from.ptr(), name.ptr())); }
void set(handle to, handle name, handle value) {
  if (PyObject_SetAttr(to.ptr(), name.ptr(), value.ptr())) throw py::error_already_set();
}
object call(handle f, handle a) {
  PyObject* args[] = {nullptr, a.ptr()};
  return checked(PyObject_Vectorcall(f.ptr(), args + 1, 1 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr));
}
object call(handle f, handle a, handle b) {
  PyObject* args[] = {nullptr, a.ptr(), b.ptr()};
  return checked(PyObject_Vectorcall(f.ptr(), args + 1, 2 | PY_VECTORCALL_ARGUMENTS_OFFSET, nullptr));
}

// The names of attributes, made once.
struct Names {
#define TURBO_NAME(name) object name = checked(PyUnicode_InternFromString(#name))
  TURBO_NAME(t); TURBO_NAME(y); TURBO_NAME(f); TURBO_NAME(h); TURBO_NAME(h_abs); TURBO_NAME(max_step); TURBO_NAME(rtol); TURBO_NAME(atol);
  TURBO_NAME(direction); TURBO_NAME(t_bound); TURBO_NAME(fun); TURBO_NAME(fun_single); TURBO_NAME(nfev); TURBO_NAME(y_old); TURBO_NAME(t_old);
  TURBO_NAME(h_previous); TURBO_NAME(error_exponent); TURBO_NAME(K); TURBO_NAME(Q); TURBO_NAME(order); TURBO_NAME(dot);
#undef TURBO_NAME
  object one = py::int_(1), two = py::int_(2);
  py::object number = py::module_::import("numpy").attr("float64"), asarray = py::module_::import("numpy").attr("asarray");
  py::object array = py::module_::import("numpy").attr("ndarray");
};
const Names& names() {
  static const Names* all = new Names;  // outlives the interpreter
  return *all;
}

// numpy's float64 is a subclass of float with the number in the same place.
object number(double value) {
  auto* type = reinterpret_cast<PyTypeObject*>(names().number.ptr());
  object made = checked(type->tp_alloc(type, 0));
  reinterpret_cast<PyFloatObject*>(made.ptr())->ob_fval = value;
  return made;
}
bool is_number(handle x) { return PyFloat_CheckExact(x.ptr()) || Py_TYPE(x.ptr()) == reinterpret_cast<PyTypeObject*>(names().number.ptr()); }
// A float or a whole number that a double holds.
bool read(handle x, double& to) {
  if (is_number(x)) {
    to = PyFloat_AS_DOUBLE(x.ptr());
    return true;
  }
  if (!PyLong_CheckExact(x.ptr())) return false;
  int over = 0;
  const long long value = PyLong_AsLongLongAndOverflow(x.ptr(), &over);
  if (over || value > (1LL << 53) || value < -(1LL << 53)) return false;
  to = static_cast<double>(value);
  return true;
}
// The numbers of an array of n doubles in a row, else null.
double* line(handle x, i64 n) {
  if (Py_TYPE(x.ptr()) != reinterpret_cast<PyTypeObject*>(names().array.ptr())) return nullptr;
  const auto a = py::reinterpret_borrow<py::array>(x);
  if (a.ndim() != 1 || a.shape(0) != n || !is_type<double>(a) || !plain(a) || (n > 1 && a.strides(0) != sizeof(double))) return nullptr;
  return static_cast<double*>(const_cast<void*>(a.data()));
}

// Whether all are finite.
TURBO_CLONES bool finite(const double* x, i64 n) {
  double sum = 0;
  for (i64 i = 0; i < n; ++i) sum += x[i] * 0.0;
  return sum == 0;
}
TURBO_CLONES void scaled(double* x, double h, i64 n) {
  for (i64 i = 0; i < n; ++i) x[i] *= h;
}
TURBO_CLONES void moved(double* x, const double* y, i64 n) {
  for (i64 i = 0; i < n; ++i) x[i] += y[i];
}
// The error of each number against what is allowed for it.
TURBO_CLONES void weighed(double* error, double h, const double* atol, i64 step, double rtol, const double* y, const double* now, double* scale, i64 n) {
  for (i64 i = 0; i < n; ++i) {
    const double a = std::fabs(y[i]), b = std::fabs(now[i]);
    scale[i] = atol[i * step] + (a >= b || a != a ? a : b) * rtol;
    error[i] = error[i] * h / scale[i];
  }
}

// The two functions that scipy's solvers put around that of the user, by their
// code, and where the second one keeps it.
struct Wrappers {
  object counting, turning;
  i64 function = 0, type = 0;
};
Wrappers& wrappers() {
  static auto* both = new Wrappers;
  return *both;
}
void know_wrappers(object counting, object turning, i64 function, i64 type) { wrappers() = {std::move(counting), std::move(turning), function, type}; }

// What the cell `at` of a function with this code holds, else nothing.
handle held(handle f, handle code, i64 at) {
  if (!PyFunction_Check(f.ptr()) || PyFunction_GetCode(f.ptr()) != code.ptr()) return {};
  PyObject* cells = PyFunction_GetClosure(f.ptr());
  return cells && at < PyTuple_GET_SIZE(cells) ? handle(PyCell_GET(PyTuple_GET_ITEM(cells, at))) : handle();
}

class Stages {
 public:
  // `rows`: K[:s].T.dot and a[:s] for each stage after the first, `last` the
  // same for the new place, `errors` for the error:
  // one that is weighed as in RK45, two as in DOP853, or none for scipy to do.
  Stages(py::array k, const std::vector<std::pair<object, object>>& rows, std::vector<double> c, std::pair<object, object> last, std::vector<std::pair<object, object>> errors)
      : k_(std::move(k)), rows_(rows), c_(std::move(c)), last_(std::move(last)), errors_(std::move(errors)) {
    n_ = k_.ndim() == 2 ? k_.shape(1) : -1;
    if (n_ < 1 || !is_type<double>(k_) || !plain(k_) || !k_.writeable() || !(k_.flags() & py::array::c_style) || k_.shape(0) != static_cast<i64>(rows_.size()) + 2 || c_.size() != rows_.size())
      throw py::value_error("stages of another shape");
    scale_.resize(static_cast<std::size_t>(n_));
  }

  // One step of the solver: whether the step size was large enough. None if
  // scipy has to do it; nothing has happened then.
  object step(handle solver) {
    const Names& name = names();
    double t, h_abs, most, rtol, direction, bound, exponent;
    const object at = get(solver, name.t), end = get(solver, name.t_bound), y = get(solver, name.y), allowed = get(solver, name.atol);
    object f = get(solver, name.f);
    if (!read(at, t) || !read(end, bound) || !read(get(solver, name.h_abs), h_abs) || !read(get(solver, name.max_step), most) || !read(get(solver, name.direction), direction) ||
        !is_number(get(solver, name.rtol)) || !read(get(solver, name.rtol), rtol) || !read(get(solver, name.error_exponent), exponent))
      return py::none();
    const double* from = line(y, n_);
    if (!from || !line(f, n_) || !py::isinstance<py::array>(allowed) || !get(solver, name.K).is(k_)) return py::none();
    const auto atol = py::reinterpret_borrow<py::array>(allowed);
    if (!is_type<double>(atol) || !plain(atol) || !(atol.ndim() == 0 || line(allowed, n_))) return py::none();
    const object fun = get(solver, name.fun), single = get(solver, name.fun_single);
    object user;
    if (held(fun, wrappers().counting, 0).is(solver) && held(single, wrappers().turning, wrappers().type).ptr() == reinterpret_cast<PyObject*>(&PyFloat_Type))
      user = py::reinterpret_borrow<object>(held(single, wrappers().turning, wrappers().function));
    const Function function{solver, fun, user};

    const double least = 10 * std::fabs(std::nextafter(t, direction * INFINITY) - t);
    if (h_abs > most) h_abs = most;
    else if (h_abs < least) h_abs = least;
    bool rejected = false;
    for (;;) {
      if (h_abs < least) return py::bool_(false);
      double h = h_abs * direction, next = t + h;
      object there, step, last;  // as scipy has them: floats of Python stay such
      if (direction * (next - bound) > 0) {
        there = end;
        step = checked(PyNumber_Subtract(there.ptr(), at.ptr()));
        last = checked(PyNumber_Add(at.ptr(), step.ptr()));
        h = PyFloat_AsDouble(step.ptr());
      } else {
        h = next - t;
        there = number(next), step = number(h), last = number(t + h);
      }
      h_abs = std::fabs(h);
      object now, slope;
      stages(function, t, y, f, h, last, now, slope);

      double norm;
      const double* to = line(now, n_);
      const auto lengths = [&](double* length) {  // of the errors, against what is allowed
        if (errors_.empty() || !to) return false;
        const double by = errors_.size() == 1 ? h : 1.0;
        for (std::size_t i = 0; i < errors_.size(); ++i) {
          const object made = call(errors_[i].first, errors_[i].second);
          double* error = line(made, n_);
          if (!error) return false;
          weighed(error, by, static_cast<const double*>(atol.data()), atol.ndim(), rtol, from, to, scale_.data(), n_);
          if (!finite(error, n_) || !finite(scale_.data(), n_)) return false;
          length[i] = std::sqrt(PyFloat_AsDouble(call(get(made, name.dot), made).ptr()));
        }
        return true;
      };
      double length[2];
      if (lengths(length)) {
        if (errors_.size() == 1) {
          norm = length[0] / std::pow(static_cast<double>(n_), 0.5);
        } else {
          const double five = PyFloat_AsDouble(squared(length[0]).ptr()), three = PyFloat_AsDouble(squared(length[1]).ptr());
          norm = five == 0 && three == 0 ? 0.0 : std::fabs(h) * five / std::sqrt((five + 0.01 * three) * static_cast<double>(n_));
        }
      } else {  // with the warnings of numpy, or in the way of a subclass
        const object sizes = checked(PyNumber_Add(allowed.ptr(), checked(PyNumber_Multiply(larger(y, now).ptr(), get(solver, name.rtol).ptr())).ptr()));
        norm = PyFloat_AsDouble(solver.attr("_estimate_error_norm")(k_, step, sizes).ptr());
      }
      if (PyErr_Occurred()) throw py::error_already_set();
      const auto power = [&] { return 0.9 * PyFloat_AsDouble(checked(PyNumber_Power(number(norm).ptr(), number(exponent).ptr(), Py_None)).ptr()); };
      if (norm < 1) {
        double factor = 10;
        if (norm != 0) {
          const double wanted = power();
          factor = wanted < 10 ? wanted : 10;
        }
        if (rejected) factor = factor < 1 ? factor : 1;
        set(solver, name.h_previous, step);
        set(solver, name.y_old, y);
        set(solver, name.t, there);
        set(solver, name.y, now);
        set(solver, name.h_abs, number(h_abs * factor));
        set(solver, name.f, slope);
        return py::bool_(true);
      }
      const double wanted = power();
      h_abs *= wanted > 0.2 ? wanted : 0.2;
      rejected = true;
    }
  }

 private:
  // That of the solver, and that of the user inside it where it is known.
  struct Function {
    handle solver, fun, user;
  };
  static object squared(double x) { return checked(PyNumber_Power(number(x).ptr(), names().two.ptr(), Py_None)); }
  object larger(handle a, handle b) const {
    const auto numpy = py::module_::import("numpy");
    return numpy.attr("maximum")(numpy.attr("abs")(a), numpy.attr("abs")(b));
  }
  double* row(i64 s) { return static_cast<double*>(k_.mutable_data()) + s * n_; }
  void put(i64 s, handle value) {
    if (const double* from = line(value, n_)) std::copy_n(from, n_, row(s));
    else k_[py::int_(s)] = value;
  }

  // The function at a time and place. A tuple or list of numbers goes to row
  // `s` as it is, with an array made of it only if `kept`; else the result.
  object slope(const Function& f, handle t, handle y, i64 s, bool kept) {
    const Names& name = names();
    object made;
    if (f.user) {
      set(f.solver, name.nfev, checked(PyNumber_Add(get(f.solver, name.nfev).ptr(), name.one.ptr())));
      made = call(f.user, t, y);
      const bool tuple = PyTuple_CheckExact(made.ptr());
      if ((tuple || PyList_CheckExact(made.ptr())) && Py_SIZE(made.ptr()) == n_) {
        double* to = row(s);
        i64 i = 0;
        double value;
        while (i < n_ && read(tuple ? PyTuple_GET_ITEM(made.ptr(), i) : PyList_GET_ITEM(made.ptr(), i), value)) spare(i++) = value;
        if (i == n_) {
          std::copy_n(scale_.data(), n_, to);
          if (!kept) return {};
          auto array = py::array_t<double>(n_);
          std::copy_n(to, n_, array.mutable_data());
          return array;
        }
      }
      if (!line(made, n_)) made = call(name.asarray, made, name.number);
    } else {
      made = call(f.fun, t, y);
    }
    put(s, made);
    return made;
  }
  double& spare(i64 i) { return scale_[static_cast<std::size_t>(i)]; }

  // y + (the stages so far, weighted) * h, in the array of the product.
  object place(const std::pair<object, object>& weights, handle y, double h) {
    object made = call(weights.first, weights.second);
    double* to = line(made, n_);
    const double* from = line(y, n_);
    if (!to || !from) throw py::value_error("a product of another shape");
    scaled(to, h, n_);
    moved(to, from, n_);
    if (!finite(to, n_)) {  // again, with the warnings of numpy
      made = call(weights.first, weights.second);
      made = checked(PyNumber_Multiply(made.ptr(), number(h).ptr()));
      made = checked(PyNumber_Add(y.ptr(), made.ptr()));
    }
    return made;
  }

  void stages(const Function& function, double t, handle y, handle f, double h, handle last, object& now, object& slope_there) {
    const i64 count = static_cast<i64>(rows_.size());
    put(0, f);
    for (i64 s = 1; s <= count; ++s) {
      const auto i = static_cast<std::size_t>(s - 1);
      const object where = place(rows_[i], y, h);
      slope(function, number(t + c_[i] * h), where, s, false);
    }
    now = place(last_, y, h);
    slope_there = slope(function, last, now, count + 1, true);
  }

  py::array k_;
  std::vector<std::pair<object, object>> rows_;
  std::vector<double> c_;
  std::pair<object, object> last_;
  std::vector<std::pair<object, object>> errors_;
  std::vector<double> scale_;
  i64 n_ = 0;
};

// Values between the two ends of a step. None if scipy has to do it.
object between(handle dense, const py::array& t) {
  const Names& name = names();
  double old, h;
  const object q = get(dense, name.Q), start = get(dense, name.y_old), order = get(dense, name.order);
  if (!read(get(dense, name.t_old), old) || !read(get(dense, name.h), h) || !is_type<double>(t) || !plain(t) || t.ndim() > 1 || !PyLong_CheckExact(order.ptr())) return py::none();
  if (!py::isinstance<py::array>(start) || !py::isinstance<py::array>(q)) return py::none();
  const i64 n = py::reinterpret_borrow<py::array>(start).size(), k = PyLong_AsLong(order.ptr()) + 1, m = t.size();
  const double* from = line(start, n);
  if (!from || k < 1 || m < 1 || (t.ndim() == 1 && m > 1 && t.strides(0) != sizeof(double))) return py::none();
  py::array_t<double> powers = t.ndim() ? py::array_t<double>({k, m}) : py::array_t<double>(k);
  const auto* x = static_cast<const double*>(t.data());
  double* p = powers.mutable_data();
  for (i64 j = 0; j < m; ++j) p[j] = (x[j] - old) / h;
  for (i64 i = 1; i < k; ++i)
    for (i64 j = 0; j < m; ++j) p[i * m + j] = p[(i - 1) * m + j] * p[j];
  const object made = call(get(q, name.dot), powers);
  if (!py::isinstance<py::array>(made)) return py::none();
  auto out = py::reinterpret_borrow<py::array>(made);
  if (!is_type<double>(out) || !(out.flags() & py::array::c_style) || out.ndim() != 1 + t.ndim() || out.shape(0) != n || out.size() != n * m) return py::none();
  auto* to = static_cast<double*>(out.mutable_data());
  for (i64 i = 0; i < n; ++i)
    for (i64 j = 0; j < m; ++j) to[i * m + j] = h * to[i * m + j] + from[i];
  if (!finite(to, n * m) || !finite(p, k * m)) return py::none();
  return made;
}

}  // namespace

void add_ode(py::module_& m) {
  py::class_<Stages>(m, "Stages")
      .def(py::init<py::array, const std::vector<std::pair<object, object>>&, std::vector<double>, std::pair<object, object>, std::vector<std::pair<object, object>>>())
      .def("step", &Stages::step);
  m.def("know_wrappers", &know_wrappers);
  m.def("between", &between);
}

}  // namespace turbosci

// Puts loops of our own into ufuncs of scipy.special.
//
// The places that a loop leaves open go to scipy's loop. It takes and clears
// the floating point flags when done, so these loops leave none either.
#include "special.h"

#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#ifdef __GLIBC__
#include <gnu/libc-version.h>
#endif

#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>

namespace turbosci {

#ifdef TURBOSCI_SPECIAL_AVX2
SpecialLoop special_avx2(const char* name);
#endif
#ifdef TURBOSCI_SPECIAL_NEON
SpecialLoop special_neon(const char* name);
#endif

namespace {

// glibc states the errors that the loops count on since 2.29. What counts is the
// library that runs, not the one at hand when this was compiled.
bool library_is_known() {
#ifdef __GLIBC__
  int major = 0, minor = 0;
  return std::sscanf(gnu_get_libc_version(), "%d.%d", &major, &minor) == 2 && 1000 * major + minor >= 2029;
#else
  return false;
#endif
}

SpecialLoop special_loop([[maybe_unused]] const char* name) {
  if (!library_is_known()) return nullptr;
  [[maybe_unused]] const char* wish = std::getenv("TURBOSCI_SIMD");
#ifdef TURBOSCI_SPECIAL_AVX2
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && !(wish && (!std::strcmp(wish, "basic") || !std::strcmp(wish, "sse4"))))
    return special_avx2(name);
#endif
#ifdef TURBOSCI_SPECIAL_NEON
  if (wish && !std::strcmp(wish, "neon")) return special_neon(name);
#endif
  return nullptr;
}

struct Held {
  PyUFuncObject* ufunc = nullptr;
  PyUFuncGenericFunction original = nullptr;
  SpecialLoop run = nullptr;  // nullptr if it does not give scipy's bits
};
constexpr int kMost = 16;
Held g_held[kMost];

void run_all(const Held& held, char** args, npy_intp n, const npy_intp* steps, void* data) {
  constexpr npy_intp kBlock = 256, kItem = sizeof(double);
  if (n < 4) return held.original(args, &n, steps, data);
  double x[kBlock], y[kBlock], asked[kBlock], found[kBlock];
  int open[kBlock];
  // A few first: where most are left open, all would be computed twice.
  for (npy_intp i = 0, length = 32; i < n; i += length, length = kBlock) {
    length = std::min(length, n - i);
    const char* in = args[0] + i * steps[0];
    char* out = args[1] + i * steps[1];
    const double* from = reinterpret_cast<const double*>(in);
    if (steps[0] != kItem || in == out) {
      for (npy_intp j = 0; j < length; ++j) x[j] = *reinterpret_cast<const double*>(in + j * steps[0]);
      from = x;
    }
    double* to = steps[1] == kItem ? reinterpret_cast<double*>(out) : y;
    const npy_intp count = held.run(from, static_cast<int>(length), to, open);
    if (count) {
      for (npy_intp j = 0; j < count; ++j) asked[j] = from[open[j]];
      char* part[] = {reinterpret_cast<char*>(asked), reinterpret_cast<char*>(found)};
      const npy_intp each[] = {kItem, kItem};
      held.original(part, &count, each, data);
      for (npy_intp j = 0; j < count; ++j) to[open[j]] = found[j];
    }
    if (to == y)
      for (npy_intp j = 0; j < length; ++j) *reinterpret_cast<double*>(out + j * steps[1]) = y[j];
    if (count > length / 2 && i + length < n) {  // scipy's numbers, mostly
      char* rest[] = {args[0] + (i + length) * steps[0], args[1] + (i + length) * steps[1]};
      const npy_intp left = n - i - length;
      return held.original(rest, &left, steps, data);
    }
  }
  std::feclearexcept(FE_ALL_EXCEPT);
}

template <int I>
void entry(char** args, const npy_intp* dims, const npy_intp* steps, void* data) {
  run_all(g_held[I], args, dims[0], steps, data);
}
template <int... I>
constexpr std::array<PyUFuncGenericFunction, sizeof...(I)> entries(std::integer_sequence<int, I...>) {
  return {entry<I>...};
}
constexpr auto kEntries = entries(std::make_integer_sequence<int, kMost>{});

// scipy may have been compiled to round in another way, and the C library may
// be another one than ours was compiled for.
bool agrees(const Held& held, void* data) {
  constexpr npy_intp kTries = 3000;
  static double x[kTries], expected[kTries], found[kTries];
  constexpr double kScales[] = {1, 3, 16, -16, 300, 1e5};
  for (npy_intp i = 0; i < kTries; ++i) {
    const double u = static_cast<double>(i) * 0.6180339887498949;
    x[i] = (u - std::floor(u)) * kScales[i % 6];
  }
  const npy_intp steps[] = {sizeof(double), sizeof(double)};
  char* args[] = {reinterpret_cast<char*>(x), reinterpret_cast<char*>(expected)};
  held.original(args, &kTries, steps, data);
  // Few at a time: where most of a block is left open the rest goes to scipy.
  for (npy_intp i = 0; i < kTries; i += 30) {
    const npy_intp n = 30;
    char* part[] = {reinterpret_cast<char*>(x + i), reinterpret_cast<char*>(found + i)};
    run_all(held, part, n, steps, data);
  }
  return std::memcmp(expected, found, sizeof found) == 0;
}

PyUFuncObject* as_ufunc(const py::object& o) {
  if (!PyObject_TypeCheck(o.ptr(), &PyUFunc_Type)) throw py::type_error("expected a ufunc");
  return reinterpret_cast<PyUFuncObject*>(o.ptr());
}

// The place of the loop for float64, or -1.
int doubles(const PyUFuncObject* u) {
  if (u->core_enabled || u->nin != 1 || u->nout != 1) return -1;
  for (int k = 0; k < u->ntypes; ++k)
    if (u->types[2 * k] == NPY_DOUBLE && u->types[2 * k + 1] == NPY_DOUBLE) return k;
  return -1;
}

int kSignature[] = {NPY_DOUBLE, NPY_DOUBLE};

// Whether the ufunc has our loop now.
bool special_start(const py::object& ufunc) {
  PyUFuncObject* u = as_ufunc(ufunc);
  const int k = doubles(u);
  if (k < 0) return false;
  int slot = 0;
  while (slot < kMost && g_held[slot].ufunc && g_held[slot].ufunc != u) ++slot;
  if (slot == kMost) return false;
  Held& held = g_held[slot];
  if (!held.ufunc) {
    const SpecialLoop run = special_loop(u->name);
    if (!run || !u->functions[k]) return false;
    Py_INCREF(u);  // its address names the slot
    held = {u, u->functions[k], run};
    if (!agrees(held, u->data ? const_cast<void*>(u->data[k]) : nullptr)) held.run = nullptr;
  }
  if (!held.run || u->functions[k] != held.original) return false;
  return PyUFunc_ReplaceLoopBySignature(u, kEntries[static_cast<std::size_t>(slot)], kSignature, nullptr) == 0;
}

void special_stop(const py::object& ufunc) {
  PyUFuncObject* u = as_ufunc(ufunc);
  const int k = doubles(u);
  for (int slot = 0; k >= 0 && slot < kMost; ++slot)
    if (g_held[slot].ufunc == u && u->functions[k] == kEntries[static_cast<std::size_t>(slot)])
      PyUFunc_ReplaceLoopBySignature(u, g_held[slot].original, kSignature, nullptr);
}

int import_numpy() {
  import_array1(-1);
  import_umath1(-1);
  return 0;
}

// Puts a method into a type of C code, which Python does not let us do.
void put_method(const py::type& type, const py::str& name, const py::object& method) {
  auto* t = reinterpret_cast<PyTypeObject*>(type.ptr());
  const auto methods = py::reinterpret_steal<py::object>(PyType_GetDict(t));
  if (!methods || PyDict_SetItem(methods.ptr(), name.ptr(), method.ptr()) != 0) throw py::error_already_set();
  PyType_Modified(t);
}

}  // namespace

void add_special(py::module_& m) {
  if (import_numpy() != 0) throw py::error_already_set();
  m.def("special_start", &special_start, py::arg("ufunc"));
  // The sum of numbers one after the other, as Python's own.
  m.def("plain_sum", [](const py::array_t<double, py::array::c_style>& x) {
    double sum = 0.0;
    const double* from = x.data();
    for (py::ssize_t i = 0; i < x.size(); ++i) sum += from[i];
    return sum;
  }, py::arg("x").noconvert());
  m.def("put_method", &put_method, py::arg("type"), py::arg("name"), py::arg("method"));
  m.def("special_stop", &special_stop, py::arg("ufunc"));
}

}  // namespace turbosci

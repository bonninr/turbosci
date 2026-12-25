// Functions of BLAS and LAPACK out of scipy's own library, so that the bits are
// the ones scipy gets, by the capsules of scipy.linalg.cython_lapack.
#pragma once

#include <pybind11/pybind11.h>

namespace turbosci {

template <class F>
F* function_of(const pybind11::object& capsule) {
  const char* name = PyCapsule_GetName(capsule.ptr());
  void* found = PyCapsule_GetPointer(capsule.ptr(), name);
  if (!found) throw pybind11::error_already_set();
  return reinterpret_cast<F*>(found);
}

using Dgbsv = void(int* n, int* kl, int* ku, int* nrhs, double* ab, int* ldab, int* pivots, double* b, int* ldb, int* info);
using Dpbtrf = void(char* uplo, int* n, int* kd, double* ab, int* ldab, int* info);

}  // namespace turbosci

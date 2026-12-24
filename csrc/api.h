// What turbonum lends to the compiled parts of its sister libraries: one pool of
// threads for all of them. `turbonum._core.api` is a capsule with this struct;
// each library keeps a copy of this file and asks for the version it knows.
// New members go to the end.
#pragma once

#include <cstddef>
#include <cstdint>

namespace turbo {

struct Api {
  static constexpr int kVersion = 1;
  static constexpr const char* kName = "turbonum.api";

  int version;
  int (*threads)();
  // job(data, 0 ... tasks - 1) on the pool, the caller included. The caller
  // must not hold the interpreter's lock, and jobs must not throw.
  void (*run)(int tasks, void (*job)(void* data, int task), void* data);
  std::size_t (*cache_size)();  // of the last level, in bytes
  // out = exp(x) with the bits of the C library, n numbers; out may be x.
  void (*exp)(const double* x, std::int64_t n, double* out);
};

}  // namespace turbo

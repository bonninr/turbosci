// Loops on the threads of turbonum.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <new>
#include <type_traits>

#include "api.h"

namespace turbosci {

const turbo::Api& api();  // valid once the module is loaded

// f(task) for tasks 0 ... tasks - 1; without the interpreter's lock.
template <class F>
void parallel(i64 tasks, F&& f) {
  struct Data {
    std::remove_reference_t<F>* f;
    std::atomic<bool> failed{false};
  } data{&f};
  const auto job = [](void* p, int task) {
    auto& d = *static_cast<Data*>(p);
    try {
      (*d.f)(static_cast<i64>(task));
    } catch (...) {
      d.failed = true;
    }
  };
  if (tasks < 1) return;
  if (tasks < 2) job(&data, 0);
  else api().run(static_cast<int>(tasks), job, &data);
  if (data.failed) throw std::bad_alloc();
}

// How many parts to cut n rows into, for `work` numbers in all: a few for each
// thread, as some threads get their core late.
inline i64 parts(i64 n, i64 work, i64 least = i64{1} << 14) {
  return std::max<i64>(1, std::min({n, work / least, i64{4} * api().threads()}));
}

// f(lo, hi) over n rows.
template <class F>
void ranges(i64 n, i64 count, F&& f) {
  parallel(count, [&](i64 t) { f(n * t / count, n * (t + 1) / count); });
}

}  // namespace turbosci

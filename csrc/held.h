// Large pieces of memory for the time of a call.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>
#include <utility>

#if defined(__linux__)
#include <stdlib.h>
#include <sys/mman.h>
#endif

#include "image_loops.h"
#include "pool.h"

namespace turbosci {

// Room for a while. The last one of up to 48 MB stays for the next call, as
// new memory costs more than what is done in it.
class Held {
 public:
  explicit Held(i64 numbers) : size_(numbers) {
    if (last().size >= numbers && !last().used.exchange(true)) {
      if (last().size >= numbers) {
        mine_ = false, data_ = last().data;
        return;
      }
      last().used = false;
    }
    data_ = allocate(numbers);
  }
  Held(const Held&) = delete;
  Held& operator=(const Held&) = delete;
  ~Held() {
    if (!mine_) {
      last().used = false;
      return;
    }
    if (size_ >= kSmall && size_ <= kMost && size_ > last().size && !last().used.exchange(true)) {
      std::swap(last().data, data_);
      last().size = size_;
      last().used = false;
    }
    std::free(data_);
  }
  double* get() const { return data_; }

 private:
  static constexpr i64 kSmall = i64{1} << 17, kMost = i64{6} << 20;
  struct Last {
    std::atomic<bool> used{false};
    std::atomic<i64> size{0};
    double* data = nullptr;
  };
  static Last& last() {  // one for the whole module
    static Last one;
    return one;
  }
  static double* allocate(i64 numbers) {
    const auto bytes = static_cast<std::size_t>(numbers) * sizeof(double);
#if defined(__linux__)
    constexpr std::size_t kPage = std::size_t{1} << 21;
    if (bytes >= 2 * kPage) {
      void* made = nullptr;
      if (posix_memalign(&made, kPage, (bytes + kPage - 1) / kPage * kPage)) throw std::bad_alloc();
      madvise(made, (bytes + kPage - 1) / kPage * kPage, MADV_HUGEPAGE);
      // Each page is touched by one thread: where several meet at a new page,
      // the system clears one for each of them and keeps one.
      parallel(static_cast<i64>((bytes + kPage - 1) / kPage), [&](i64 page) { static_cast<volatile char*>(made)[page * static_cast<i64>(kPage)] = 0; });
      return static_cast<double*>(made);
    }
#endif
    auto* made = static_cast<double*>(std::malloc(std::max<std::size_t>(bytes, 1)));
    if (!made) throw std::bad_alloc();
    return made;
  }

  i64 size_;
  bool mine_ = true;
  double* data_ = nullptr;
};

}  // namespace turbosci

// Filters and interpolation of scipy.ndimage on all cores. Each function says
// whether it did the work: None or False leave the call to scipy, with nothing
// written that scipy does not write again.
//
// The order of all sums and the treatment of the edges are those of
// scipy.ndimage (BSD-3-Clause); see NOTICE.
#include "image.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "arrays.h"
#include "image_loops.h"
#include "pool.h"

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace turbosci {

extern const Loops kBasic;
#if defined(TURBOSCI_X86)
extern const Loops kSse4, kAvx2;
#if defined(_MSC_VER) && !defined(__clang__)
static bool has_avx2() {
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuid(r, 1);
  if (!(r[2] >> 27 & 1) || !(r[2] >> 28 & 1) || (_xgetbv(0) & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return r[1] >> 5 & 1;
}
#endif
#endif

const Loops& loops() {
  static const Loops& chosen = []() -> const Loops& {
    const char* wish = std::getenv("TURBOSCI_SIMD");
    const auto is = [wish](const char* name) { return wish && !std::strcmp(wish, name); };
#if defined(TURBOSCI_X86)
#if defined(_MSC_VER) && !defined(__clang__)
    const bool avx2 = has_avx2(), sse4 = avx2;
#else
    __builtin_cpu_init();
    const bool avx2 = __builtin_cpu_supports("avx2");
    const bool sse4 = __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("popcnt");
#endif
    if (is("sse4") && sse4) return kSse4;
    if (avx2 && !is("basic")) return kAvx2;
    if (sse4 && !is("basic")) return kSse4;
#endif
    (void)is;
    return kBasic;
  }();
  return chosen;
}

namespace {

enum Mode : int { kNearest = 0, kWrap = 1, kReflect = 2, kMirror = 3, kConstant = 4, kGridWrap = 5, kGridConstant = 6 };

// The place in a line of n numbers that stands for place i; -1 if there is none.
i64 reached(i64 i, i64 n, int mode) {
  if (i >= 0 && i < n) return i;
  switch (mode) {
    case kNearest: return i < 0 ? 0 : n - 1;
    case kWrap: case kGridWrap: return (i % n + n) % n;
    case kReflect: i = (i % (2 * n) + 2 * n) % (2 * n); return i < n ? i : 2 * n - 1 - i;
    case kMirror:
      if (n == 1) return 0;
      i = (i % (2 * n - 2) + 2 * n - 2) % (2 * n - 2);
      return i < n ? i : 2 * n - 2 - i;
    default: return -1;
  }
}

// Two arrays of the same shape and type, the second one writable.
bool alike(const py::array& x, const py::array& out) {
  if (!plain(x) || !plain(out) || !out.writeable() || x.ndim() != out.ndim()) return false;
  for (py::ssize_t i = 0; i < x.ndim(); ++i)
    if (x.shape(i) != out.shape(i)) return false;
  return true;
}

// Calls f with a number of the type that the arrays hold; false for others.
template <class F>
bool typed(const py::array& x, const py::array& out, F&& f) {
  if (is_type<double>(x) && is_type<double>(out)) return f(0.0);
  if (is_type<float>(x) && is_type<float>(out)) return f(0.0f);
  return false;
}

// ---- Filters along one axis ------------------------------------------------

enum class Kind { correlate, uniform, low, high };

struct Line {
  Kind kind;
  const double* weights;  // correlate
  i64 size, before, after;
  int symmetric, mode;
  double value;  // outside, with kConstant
};

constexpr i64 kFewTaps = 8;  // of a window that is looked through one by one

template <class T>
class Along {
 public:
  Along(const Line& f, const T* x, T* out, i64 outer, i64 n, i64 inner)
      : f_(f), x_(x), out_(out), outer_(outer), n_(n), inner_(inner), in_place_(x == out), value_(static_cast<T>(f.value)) {}

  bool run() {
    if (f_.kind == Kind::low || f_.kind == Kind::high) {
      if (std::isnan(f_.value)) return false;
      if (in_place_ && any_nan()) return false;
    }
    if (inner_ == 1) lines();
    else if (in_place_ || f_.kind == Kind::uniform) columns();
    else rows();
    return !nan_;
  }

  // This filter along the first axis of a matrix and `next` along the second,
  // in one go: a row is still in the first cache when its turn comes again.
  bool run_with(const Along& next, T* out) {
    if (f_.kind == Kind::uniform || next.f_.kind == Kind::uniform || ordered() != next.ordered()) return false;
    if (ordered() && (f_.size > kFewTaps || std::isnan(f_.value) || std::isnan(next.f_.value))) return false;
    const i64 width = inner_, length = next.f_.before + width + next.f_.after;
    const bool past = goes_past(2 * n_ * width * static_cast<i64>(sizeof(T)));
    ranges(n_, parts(n_, n_ * width), [&](i64 lo, i64 hi) {
      const std::vector<T> outside(static_cast<std::size_t>(width), value_);
      const auto line = room<T>(length);
      const RowOut<T> made(width, past);
      std::vector<const T*> rows(static_cast<std::size_t>(f_.size)), taps = next.taps(line.get());
      for (i64 r = lo; r < hi; ++r) {
        if (ordered() && of<T>().has_nan(x_ + r * width, width)) nan_ = true;
        if (nan_) return;
        for (i64 k = 0; k < f_.size; ++k) {
          const i64 from = reached(r + k - f_.before, n_, f_.mode);
          rows[static_cast<std::size_t>(k)] = from < 0 ? outside.data() : x_ + from * width;
        }
        T* first = line.get() + next.f_.before;
        if (ordered()) of<T>().window(rows.data(), f_.size, highest(), width, first);
        else correlate(rows.data(), width, first);
        next.extend(line.get());
        T* to = made.at(out + r * width);
        if (!next.ordered()) next.correlate(taps.data(), width, to);
        else if (next.f_.size <= kFewTaps) of<T>().window(taps.data(), next.f_.size, next.highest(), width, to);
        else next.windows(line.get(), 1, width, to);
        made.done(out + r * width);
      }
    });
    return !nan_;
  }

  // This filter along the second axis and `next` along the first: it needs a
  // few rows of this one at a time.
  bool run_before(const Along& next, T* out) {
    if (f_.kind != Kind::correlate || next.f_.kind != Kind::correlate) return false;
    const i64 rows = outer_, width = n_, slots = next.f_.size + 1;
    const bool past = goes_past(2 * rows * width * static_cast<i64>(sizeof(T)));
    ranges(rows, parts(rows, rows * width), [&](i64 lo, i64 hi) {
      const std::vector<T> outside(static_cast<std::size_t>(width), next.value_);
      const auto line = room<T>(f_.before + width + f_.after), held = room<T>(slots * width);
      const RowOut<T> made(width, past);
      const auto taps = this->taps(line.get());
      std::vector<const T*> found(static_cast<std::size_t>(next.f_.size));
      std::vector<i64> of_slot(static_cast<std::size_t>(slots), -1), used(static_cast<std::size_t>(slots), 0);
      const auto row = [&](i64 number, i64 now) {
        std::size_t oldest = 0;
        for (std::size_t s = 0; s < used.size(); ++s) {
          if (of_slot[s] == number) {
            used[s] = now;
            return held.get() + static_cast<i64>(s) * width;
          }
          if (used[s] < used[oldest]) oldest = s;
        }
        T* to = held.get() + static_cast<i64>(oldest) * width;
        std::memcpy(line.get() + f_.before, x_ + number * width, static_cast<std::size_t>(width) * sizeof(T));
        extend(line.get());
        correlate(taps.data(), width, to);
        of_slot[oldest] = number;
        used[oldest] = now;
        return to;
      };
      for (i64 r = lo; r < hi; ++r) {
        for (i64 k = 0; k < next.f_.size; ++k) {
          const i64 from = reached(r + k - next.f_.before, rows, next.f_.mode);
          found[static_cast<std::size_t>(k)] = from < 0 ? outside.data() : row(from, r - lo + 1);
        }
        next.correlate(found.data(), width, made.at(out + r * width));
        made.done(out + r * width);
      }
    });
    return true;
  }

 private:
  bool highest() const { return f_.kind == Kind::high; }
  std::vector<const T*> taps(const T* line) const {
    std::vector<const T*> all(static_cast<std::size_t>(f_.size));
    for (i64 k = 0; k < f_.size; ++k) all[static_cast<std::size_t>(k)] = line + k;
    return all;
  }
  bool ordered() const { return f_.kind == Kind::low || f_.kind == Kind::high; }

  bool any_nan() const {
    std::atomic<bool> found{false};
    const i64 size = outer_ * n_ * inner_;
    ranges(size, parts(size, size), [&](i64 lo, i64 hi) {
      if (!found && of<T>().has_nan(x_ + lo, hi - lo)) found = true;
    });
    return found;
  }

  // The numbers of a line with those past its ends.
  void extend(T* line) const {
    T* at = line + f_.before;
    for (i64 i = -f_.before; i < 0; ++i) at[i] = past(at, i);
    for (i64 i = n_; i < n_ + f_.after; ++i) at[i] = past(at, i);
  }
  T past(const T* at, i64 i) const {
    const i64 from = reached(i, n_, f_.mode);
    return from < 0 ? value_ : at[from];
  }

  void lines() {
    const i64 length = f_.before + n_ + f_.after;
    const bool past = !in_place_ && goes_past(2 * outer_ * n_ * static_cast<i64>(sizeof(T)));
    if (f_.kind == Kind::uniform) return means();
    ranges(outer_, parts(outer_, outer_ * n_), [&](i64 lo, i64 hi) {
      const auto line = room<T>(length);
      const RowOut<T> made(n_, past);
      std::vector<const T*> taps(static_cast<std::size_t>(f_.size));
      for (i64 k = 0; k < f_.size; ++k) taps[static_cast<std::size_t>(k)] = line.get() + k;
      for (i64 o = lo; o < hi; ++o) {
        copy_numbers(x_ + o * n_, n_, line.get() + f_.before);
        extend(line.get());
        T* to = made.at(out_ + o * n_);
        if (f_.kind == Kind::correlate) {
          correlate(taps.data(), n_, to);
        } else {
          if (!in_place_ && of<T>().has_nan(line.get(), length)) {
            nan_ = true;
            return;
          }
          if (f_.size <= kFewTaps) of<T>().window(taps.data(), f_.size, highest(), n_, to);
          else windows(line.get(), 1, n_, to);
        }
        made.done(out_ + o * n_);
      }
    });
  }

  void correlate(const T* const* taps, i64 n, T* to) const {
    const i64 half = f_.size / 2;
    of<T>().correlate1d(taps, f_.weights, half, f_.size - half - 1, f_.symmetric, n, to);
  }

  // Windows over the rows of `held`, `width` numbers each and size - 1 of them
  // more than there are results: twice as long with every step.
  void windows(T* held, i64 width, i64 count, T* to) const {
    i64 done = 1, rows = count + f_.size - 1;
    for (; 2 * done <= f_.size; done *= 2) {
      rows -= done;
      of<T>().doubled(held, done * width, highest(), rows * width);
    }
    const T* taps[2] = {held, held + (f_.size - done) * width};
    of<T>().window(taps, 2, highest(), count * width, to);
  }

  // Running means over the lines, eight side by side if they fit in the cache
  // and there are enough of them. A line on its own waits for its sums.
  void means() {
    const i64 length = f_.before + n_ + f_.after, groups = (outer_ + kLanes - 1) / kLanes, size = outer_ * n_;
    const i64 threads = std::max<i64>(1, std::min<i64>(api().threads(), size >> 14));
    const auto turns = [&](i64 tasks) { return (tasks + threads - 1) / threads; };
    if (length > 8192 || 4 * turns(groups) > turns(outer_)) {
      ranges(outer_, parts(outer_, size), [&](i64 lo, i64 hi) {
        const auto held = in_place_ ? room<T>(n_) : nullptr;
        for (i64 o = lo; o < hi; ++o) mean_of(x_ + o * n_, held.get(), out_ + o * n_);
      });
      return;
    }
    ranges(groups, parts(groups, size), [&](i64 lo, i64 hi) {
      const auto held = room<double>(length * kLanes);
      const auto spare = room<T>(n_);
      double* first = held.get() + f_.before * kLanes;
      for (i64 g = lo; g < hi; ++g) {
        const T* from[kLanes];
        T* to[kLanes];
        for (i64 l = 0; l < kLanes; ++l) {
          const i64 o = g * kLanes + l;
          from[l] = x_ + std::min(o, outer_ - 1) * n_;
          to[l] = o < outer_ ? out_ + o * n_ : spare.get();
        }
        of<T>().gather(from, n_, first);
        extend_lanes(first);
        of<T>().running(held.get(), f_.size, n_);
        of<T>().scatter(held.get(), n_, to);
      }
    });
  }
  // Numbers first ... first + count - 1 of a line that goes on past its ends.
  void numbers(const T* line, i64 first, i64 count, T* to) const {
    const i64 end = first + count, inner = std::clamp<i64>(0, first, end), outer = std::clamp<i64>(n_, inner, end);
    const auto past = [&](i64 lo, i64 hi) {
      // The first fold goes back or on in steps of one.
      const i64 far = lo < 0 ? -lo : hi - n_;
      const i64 from = lo < hi ? reached(lo, n_, f_.mode) : 0, next = lo + 1 < hi ? reached(lo + 1, n_, f_.mode) : from;
      if (from < 0) std::fill(to + (lo - first), to + (hi - first), value_);
      else if (far < n_)
        for (i64 i = lo; i < hi; ++i) to[i - first] = line[from + (i - lo) * (next - from)];
      else
        for (i64 i = lo; i < hi; ++i) to[i - first] = line[reached(i, n_, f_.mode)];
    };
    past(first, inner);
    std::copy(line + inner, line + outer, to + (inner - first));
    past(outer, end);
  }
  // Of one line; `held` has room for it if the results overwrite it.
  void mean_of(const T* line, T* held, T* out) const {
    if (held) {
      copy_numbers(line, n_, held);
      line = held;
    }
    constexpr i64 kBlock = 256;
    T add[kBlock], drop[kBlock];
    double sum = 0.0;
    for (i64 k = 0; k < f_.size; k += kBlock) {
      const i64 count = std::min(kBlock, f_.size - k);
      numbers(line, k - f_.before, count, add);
      for (i64 j = 0; j < count; ++j) sum += static_cast<double>(add[j]);
    }
    const auto size = static_cast<double>(f_.size);
    out[0] = static_cast<T>(sum / size);
    // Result i takes number i + after in and i - 1 - before out.
    const i64 low = f_.before + 1, high = n_ - f_.after;
    for (i64 i = 1; i < n_;) {
      if (i >= low && i < high) {
        sum = of<T>().running_line(sum, line + i + f_.after, line + i - 1 - f_.before, size, high - i, out + i);
        i = high;
        continue;
      }
      const i64 count = std::min(kBlock, (i < low && low < high ? low : n_) - i);
      numbers(line, i + f_.after, count, add);
      numbers(line, i - 1 - f_.before, count, drop);
      sum = of<T>().running_line(sum, add, drop, size, count, out + i);
      i += count;
    }
  }
  void extend_lanes(double* first) const {
    const auto fill = [&](i64 i) {
      const i64 from = reached(i, n_, f_.mode);
      if (from < 0) std::fill_n(first + i * kLanes, kLanes, f_.value);
      else std::memcpy(first + i * kLanes, first + from * kLanes, kLanes * sizeof(double));
    };
    for (i64 i = -f_.before; i < 0; ++i) fill(i);
    for (i64 i = n_; i < n_ + f_.after; ++i) fill(i);
  }

  // Row by row: each one is made of the rows around it.
  void rows() {
    constexpr i64 kWidth = 1024;
    const i64 total = outer_ * n_, size = total * inner_, chunk = std::max<i64>(16, f_.size);
    const bool past = goes_past(2 * size * static_cast<i64>(sizeof(T)));
    const bool deep = ordered() && f_.size > kFewTaps;
    ranges(total, parts(total, size), [&](i64 lo, i64 hi) {
      const std::vector<T> outside(static_cast<std::size_t>(std::min(kWidth, inner_)), value_);
      const auto held = deep ? room<T>((chunk + f_.size) * std::min(kWidth, inner_)) : nullptr;
      const RowOut<T> made(inner_, past && inner_ <= kWidth * 4 && !deep);
      std::vector<const T*> taps(static_cast<std::size_t>(f_.size));
      const auto row = [&](i64 o, i64 i, i64 c) {
        const i64 from = reached(i, n_, f_.mode);
        return from < 0 ? outside.data() : x_ + (o * n_ + from) * inner_ + c;
      };
      for (i64 r = lo; r < hi;) {
        const i64 o = r / n_, i0 = r % n_;
        if (ordered() && !deep && of<T>().has_nan(x_ + r * inner_, inner_)) {
          nan_ = true;
          return;
        }
        if (deep) {
          const i64 count = std::min({chunk, hi - r, n_ - i0});
          for (i64 c = 0; c < inner_; c += kWidth) {
            const i64 width = std::min(kWidth, inner_ - c);
            for (i64 k = 0; k < count + f_.size - 1; ++k)
              std::memcpy(held.get() + k * width, row(o, i0 + k - f_.before, c), static_cast<std::size_t>(width) * sizeof(T));
            if (of<T>().has_nan(held.get(), (count + f_.size - 1) * width)) {
              nan_ = true;
              return;
            }
            const auto block = room<T>(count * width);
            windows(held.get(), width, count, block.get());
            for (i64 k = 0; k < count; ++k)
              std::memcpy(out_ + (r + k) * inner_ + c, block.get() + k * width, static_cast<std::size_t>(width) * sizeof(T));
          }
          r += count;
          continue;
        }
        T* to = made.at(out_ + r * inner_);
        for (i64 c = 0; c < inner_; c += kWidth) {
          const i64 width = std::min(kWidth, inner_ - c);
          for (i64 k = 0; k < f_.size; ++k) taps[static_cast<std::size_t>(k)] = row(o, i0 + k - f_.before, c);
          if (f_.kind == Kind::correlate) correlate(taps.data(), width, to + c);
          else of<T>().window(taps.data(), f_.size, highest(), width, to + c);
        }
        made.done(out_ + r * inner_);
        ++r;
      }
    });
  }

  // Column by column, a few dozen at a time: for running sums, which start at
  // the first row, and where rows are overwritten that others still need.
  void columns() {
    const i64 most = f_.kind == Kind::uniform && !in_place_ ? 128 : 32;
    const i64 blocks = (inner_ + most - 1) / most, count = outer_ * blocks;
    ranges(count, parts(count, outer_ * n_ * inner_), [&](i64 lo, i64 hi) {
      const std::vector<T> outside(static_cast<std::size_t>(most), value_);
      const auto held = in_place_ ? room<T>(n_ * most) : nullptr;
      std::vector<const T*> taps(static_cast<std::size_t>(f_.size));
      double sum[128];
      for (i64 b = lo; b < hi; ++b) {
        const i64 o = b / blocks, c = b % blocks * most, width = std::min(most, inner_ - c);
        const T* from = x_ + o * n_ * inner_ + c;
        T* to = out_ + o * n_ * inner_ + c;
        i64 step = inner_;
        if (in_place_) {
          for (i64 i = 0; i < n_; ++i) std::memcpy(held.get() + i * width, from + i * inner_, static_cast<std::size_t>(width) * sizeof(T));
          from = held.get();
          step = width;
        }
        const auto row = [&](i64 i) {
          const i64 at = reached(i, n_, f_.mode);
          return at < 0 ? outside.data() : from + at * step;
        };
        if (f_.kind != Kind::uniform) {
          for (i64 i = 0; i < n_; ++i) {
            for (i64 k = 0; k < f_.size; ++k) taps[static_cast<std::size_t>(k)] = row(i + k - f_.before);
            if (f_.kind == Kind::correlate) correlate(taps.data(), width, to + i * inner_);
            else of<T>().window(taps.data(), f_.size, highest(), width, to + i * inner_);
          }
          continue;
        }
        const double size = static_cast<double>(f_.size);
        std::fill_n(sum, width, 0.0);
        for (i64 k = 0; k < f_.size; ++k) {
          const T* add = row(k - f_.before);
          for (i64 j = 0; j < width; ++j) sum[j] += static_cast<double>(add[j]);
        }
        for (i64 j = 0; j < width; ++j) to[j] = static_cast<T>(sum[j] / size);
        for (i64 i = 1; i < n_; ++i) {
          const T* add = row(i + f_.size - 1 - f_.before);
#if defined(__GNUC__)
          if (!in_place_ && i + f_.size + 8 < n_)
            for (i64 j = 0; j < width; j += 64 / static_cast<i64>(sizeof(T))) __builtin_prefetch(add + 8 * step + j);
#endif
          of<T>().moved(sum, add, row(i - 1 - f_.before), size, width, to + i * inner_);
        }
      }
    });
  }

  const Line& f_;
  const T* x_;
  T* out_;
  i64 outer_, n_, inner_;
  bool in_place_;
  T value_;
  std::atomic<bool> nan_{false};
};

bool overlap(const py::array& x, const py::array& y) {
  const auto a = reinterpret_cast<std::uintptr_t>(x.data()), b = reinterpret_cast<std::uintptr_t>(y.data());
  return a < b + static_cast<std::size_t>(y.nbytes()) && b < a + static_cast<std::size_t>(x.nbytes());
}

// A filter as Python gives it: kind, weights or None, size, mode, value
// outside, origin.
using Given = std::tuple<std::string, py::object, i64, int, double, i64>;

// False for filters that are left to scipy. `kept` holds the weights.
bool read_filter(const Given& given, py::array_t<double, py::array::c_style>& kept, Line& f) {
  const auto& [kind, weights, size, mode, value, origin] = given;
  if (mode < 0 || mode > kGridConstant) return false;
  f = Line{};
  f.kind = kind == "correlate" ? Kind::correlate : kind == "uniform" ? Kind::uniform : kind == "minimum" ? Kind::low : Kind::high;
  f.size = size;
  if (f.kind == Kind::correlate) {
    kept = weights.cast<py::array_t<double, py::array::c_style>>();
    f.size = kept.size();
    f.weights = kept.data();
    const i64 half = f.size / 2;
    if (f.size & 1) {
      const auto pairs = [&](double sign) {
        for (i64 i = 1; i <= half; ++i)
          if (std::fabs(f.weights[half + i] - sign * f.weights[half - i]) > std::numeric_limits<double>::epsilon()) return false;
        return true;
      };
      f.symmetric = pairs(1.0) ? 1 : pairs(-1.0) ? -1 : 0;
    }
  }
  if (f.size < 1) return false;
  f.before = f.size / 2 + origin;
  f.after = f.size - f.size / 2 - 1 - origin;
  f.mode = mode;
  f.value = value;
  return f.before >= 0 && f.after >= 0;
}

// Whether the value outside is the same number in the type of the image.
template <class T>
bool fits(const Line& f) {
  return (f.mode != kConstant && f.mode != kGridConstant) || static_cast<double>(static_cast<T>(f.value)) == f.value;
}

bool filter1d(const py::array& x, const Given& given, int axis, py::array& out) {
  if (!alike(x, out) || axis < 0 || axis >= x.ndim()) return false;
  if (overlap(x, out) && x.data() != out.data()) return false;
  py::array_t<double, py::array::c_style> kept;
  Line f;
  if (!read_filter(given, kept, f)) return false;
  const Shape s(x, axis);
  return typed(x, out, [&](auto zero) {
    using T = decltype(zero);
    if (!fits<T>(f)) return false;
    const auto* from = static_cast<const T*>(x.data());
    auto* to = static_cast<T*>(out.mutable_data());
    py::gil_scoped_release nogil;
    return Along<T>(f, from, to, s.outer, s.n, s.inner).run();
  });
}

// Two filters of a matrix: the first one along `axis`, the second along the
// other axis.
bool filter_both(const py::array& x, const Given& first, int axis, const Given& second, py::array& out) {
  if (!alike(x, out) || x.ndim() != 2 || overlap(x, out)) return false;
  py::array_t<double, py::array::c_style> kept, kept_too;
  Line f, g;
  if (!read_filter(first, kept, f) || !read_filter(second, kept_too, g)) return false;
  return typed(x, out, [&](auto zero) {
    using T = decltype(zero);
    if (!fits<T>(f) || !fits<T>(g)) return false;
    const auto* from = static_cast<const T*>(x.data());
    auto* to = static_cast<T*>(out.mutable_data());
    const i64 n = x.shape(0), width = x.shape(1);
    py::gil_scoped_release nogil;
    if (axis == 0) return Along<T>(f, from, to, 1, n, width).run_with(Along<T>(g, nullptr, to, n, width, 1), to);
    return Along<T>(f, from, to, n, width, 1).run_before(Along<T>(g, nullptr, to, 1, n, width), to);
  });
}

// The prefilter of splines. poles and powers of poles as scipy has them.
bool spline1d(const py::array& x, const std::vector<double>& poles, int axis, py::array& out, int mode) {
  if (!alike(x, out) || axis < 0 || axis >= x.ndim()) return false;
  if (overlap(x, out) && x.data() != out.data()) return false;
  const Shape s(x, axis);
  if (s.n < 2) return false;
  const Edge edge = mode == kGridWrap ? Edge::wrap : mode == kNearest || mode == kReflect ? Edge::reflect : Edge::mirror;
  double gain = 1.0;
  std::vector<double> powers;
  for (const double z : poles) {
    gain *= (1.0 - z) * (1.0 - 1.0 / z);
    powers.push_back(std::pow(z, static_cast<double>(edge == Edge::mirror ? s.n - 1 : s.n)));
  }
  const auto work = [&](auto of_x, auto of_out) {
    using S = decltype(of_x);
    using T = decltype(of_out);
    const auto* from = static_cast<const S*>(x.data());
    auto* to = static_cast<T*>(out.mutable_data());
    py::gil_scoped_release nogil;
    const i64 n = s.n, size = s.lines() * n, blocks = s.blocks(), width = s.together();
    ranges(blocks, parts(blocks, size), [&](i64 lo, i64 hi) {
      const auto held = room<double>(n * width);
      const auto spare = room<T>(n * kLanes);
      for (i64 b = lo; b < hi; ++b) {
        read_lines(from, s, b, held.get(), n);
        for (i64 g = 0; g < groups(s, b); ++g)
          loops().spline(held.get() + g * n * kLanes, n, poles.data(), powers.data(), static_cast<int>(poles.size()), gain, edge);
        write_lines<T>(held.get(), n, s, b, to, nullptr, spare.get());
      }
    });
    return true;
  };
  if (is_type<double>(x) && is_type<double>(out)) return work(0.0, 0.0);
  if (is_type<float>(x) && is_type<double>(out)) return work(0.0f, 0.0);
  if (is_type<float>(x) && is_type<float>(out)) return work(0.0f, 0.0f);
  return false;
}

// ---- Filters with a footprint ----------------------------------------------

// The taps of a footprint in the order of its places, by the row they are in.
struct Taps2 {
  struct Row {
    std::vector<i64> lead;  // steps on the axes before the last
    i64 first, end;         // its taps
  };
  std::vector<Row> rows;
  std::vector<i64> last;  // step on the last axis for each tap
  i64 before = 0, after = 0;

  Taps2(const std::vector<bool>& used, const std::vector<i64>& shape, const std::vector<i64>& origins) {
    const std::size_t axes = shape.size();
    std::vector<i64> at(axes, 0);
    for (std::size_t k = 0; k < used.size(); ++k) {
      if (used[k]) {
        std::vector<i64> lead(axes - 1);
        for (std::size_t a = 0; a + 1 < axes; ++a) lead[a] = at[a] - (shape[a] / 2 + origins[a]);
        const i64 step = at[axes - 1] - (shape[axes - 1] / 2 + origins[axes - 1]), tap = static_cast<i64>(last.size());
        if (rows.empty() || rows.back().lead != lead) rows.push_back({lead, tap, tap});
        ++rows.back().end;
        last.push_back(step);
        before = std::max(before, -step);
        after = std::max(after, step);
      }
      for (std::size_t a = axes; a-- > 0;) {
        if (++at[a] < shape[a]) break;
        at[a] = 0;
      }
    }
  }
};

// Rows of an image with the numbers past their ends, those used last.
template <class S, class T>
class Rows {
 public:
  Rows(const S* x, const std::vector<i64>& shape, const Taps2& taps, int mode, T value, bool look)
      : x_(x), shape_(shape), taps_(taps), mode_(mode), value_(value), look_(look), n_(shape.back()),
        width_((taps.before + n_ + taps.after + 7) / 8 * 8 + 8), slots_(2 * static_cast<i64>(taps.rows.size()) + 1),
        held_(room<T>(slots_ * width_)), of_(static_cast<std::size_t>(slots_), -2), used_(static_cast<std::size_t>(slots_), 0),
        odd_(static_cast<std::size_t>(slots_), 0) {}

  // What each tap reads in row r of the image. Returns whether one of the rows
  // has a NaN or a negative zero, if asked to look.
  bool find(i64 r, const T** tap) {
    i64 at[32];
    const std::size_t lead = shape_.size() - 1;
    for (std::size_t a = lead; a-- > 0; r /= shape_[a]) at[a] = r % shape_[a];
    ++now_;
    bool odd = false;
    for (const auto& row : taps_.rows) {
      i64 number = 0;
      for (std::size_t a = 0; a < lead && number >= 0; ++a) {
        const i64 i = reached(at[a] + row.lead[a], shape_[a], mode_);
        number = i < 0 ? -1 : number * shape_[a] + i;
      }
      const i64 slot = get(number);
      odd |= odd_[static_cast<std::size_t>(slot)] != 0;
      const T* first = held_.get() + slot * width_ + taps_.before;
      for (i64 k = row.first; k < row.end; ++k) tap[k] = first + taps_.last[static_cast<std::size_t>(k)];
    }
    return odd;
  }

 private:
  i64 get(i64 number) {  // -1: outside of the image
    i64 oldest = 0;
    for (i64 s = 0; s < slots_; ++s) {
      const auto u = static_cast<std::size_t>(s);
      if (of_[u] == number) {
        used_[u] = now_;
        return s;
      }
      if (used_[u] < used_[static_cast<std::size_t>(oldest)]) oldest = s;
    }
    const auto u = static_cast<std::size_t>(oldest);
    of_[u] = number;
    used_[u] = now_;
    T* first = held_.get() + oldest * width_ + taps_.before;
    if (number < 0) {
      std::fill_n(first - taps_.before, taps_.before + n_ + taps_.after, value_);
    } else {
      const S* from = x_ + number * n_;
      if constexpr (std::is_same_v<S, T>) copy_numbers(from, n_, first);
      else for (i64 j = 0; j < n_; ++j) first[j] = static_cast<T>(from[j]);
      const auto past = [&](i64 j) {
        const i64 at = reached(j, n_, mode_);
        first[j] = at < 0 ? value_ : first[at];
      };
      for (i64 j = -taps_.before; j < 0; ++j) past(j);
      for (i64 j = n_; j < n_ + taps_.after; ++j) past(j);
    }
    if constexpr (std::is_floating_point_v<T>)
      if (look_) odd_[u] = of<T>().is_odd(first - taps_.before, taps_.before + n_ + taps_.after);
    return oldest;
  }

  const S* x_;
  const std::vector<i64>& shape_;
  const Taps2& taps_;
  int mode_;
  T value_;
  bool look_;
  i64 n_, width_, slots_, now_ = 0;
  std::unique_ptr<T[]> held_;
  std::vector<i64> of_, used_;
  std::vector<char> odd_;
};

std::vector<i64> shape_of(const py::array& x) { return {x.shape(), x.shape() + x.ndim()}; }

using Flags = py::array_t<bool, py::array::c_style | py::array::forcecast>;

std::vector<bool> used_of(const Flags& footprint) { return std::vector<bool>(footprint.data(), footprint.data() + footprint.size()); }

// row(taps, out, odd) for every row of the image, on all cores.
template <class S, class T, class Out, class Work>
void each_row(const S* x, Out* out, const std::vector<i64>& shape, const Taps2& taps, int mode, T value, bool look, Work&& work) {
  const i64 n = shape.back();
  i64 rows = 1;
  for (std::size_t a = 0; a + 1 < shape.size(); ++a) rows *= shape[a];
  const i64 many = static_cast<i64>(taps.last.size()), size = rows * n;
  const bool past = goes_past(size * static_cast<i64>(sizeof(S) + sizeof(Out)));
  ranges(rows, parts(rows, size * std::max<i64>(1, many / 4)), [&](i64 lo, i64 hi) {
    Rows<S, T> source(x, shape, taps, mode, value, look);
    const RowOut<Out> made(n, past);
    std::vector<const T*> tap(static_cast<std::size_t>(many));
    for (i64 r = lo; r < hi; ++r) {
      const bool odd = source.find(r, tap.data());
      if (!work(tap.data(), r, made.at(out + r * n), odd)) return;
      made.done(out + r * n);
    }
  });
}

bool with_footprint(const py::array& x, const py::array& footprint, const py::array& out, int mode) {
  return alike(x, out) && x.ndim() > 1 && x.ndim() < 32 && footprint.ndim() == x.ndim() && footprint.size() > 0 && mode >= 0 &&
         mode <= kGridConstant && !overlap(x, out) && !overlap(footprint, out);
}

bool correlate(const py::array& x, const py::array_t<double, py::array::c_style | py::array::forcecast>& weights, py::array& out, int mode,
               double value, const std::vector<i64>& origins) {
  if (!with_footprint(x, weights, out, mode) || static_cast<i64>(origins.size()) != x.ndim()) return false;
  std::vector<bool> used;
  std::vector<double> w;
  for (i64 k = 0; k < weights.size(); ++k) {
    used.push_back(std::fabs(weights.data()[k]) > std::numeric_limits<double>::epsilon());
    if (used.back()) w.push_back(weights.data()[k]);
  }
  if (w.empty()) return false;
  const auto shape = shape_of(x);
  const Taps2 taps(used, shape_of(weights), origins);
  return typed(x, out, [&](auto zero) {
    using T = decltype(zero);
    const auto* from = static_cast<const T*>(x.data());
    auto* to = static_cast<T*>(out.mutable_data());
    py::gil_scoped_release nogil;
    each_row(from, to, shape, taps, mode, value, false, [&](const double* const* tap, i64, T* row, bool) {
      of<T>().weighted(tap, w.data(), static_cast<i64>(w.size()), shape.back(), row);
      return true;
    });
    return true;
  });
}

bool extreme(const py::array& x, const Flags& footprint, const py::object& structure, py::array& out, int mode, double value,
             const std::vector<i64>& origins, bool minimum) {
  if (!with_footprint(x, footprint, out, mode) || static_cast<i64>(origins.size()) != x.ndim()) return false;
  const auto used = used_of(footprint);
  std::vector<double> add;
  if (!structure.is_none()) {
    const auto s = structure.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
    if (s.size() != footprint.size() || !is_type<double>(x)) return false;
    for (std::size_t k = 0; k < used.size(); ++k)
      if (used[k]) add.push_back(minimum ? -s.data()[k] : s.data()[k]);
  }
  const auto shape = shape_of(x);
  const Taps2 taps(used, shape_of(footprint), origins);
  if (taps.last.empty()) return false;
  return typed(x, out, [&](auto zero) {
    using T = decltype(zero);
    const auto* from = static_cast<const T*>(x.data());
    auto* to = static_cast<T*>(out.mutable_data());
    py::gil_scoped_release nogil;
    each_row(from, to, shape, taps, mode, static_cast<T>(value), false, [&](const T* const* tap, i64, T* row, bool) {
      of<T>().extreme(tap, add.empty() ? nullptr : add.data(), static_cast<i64>(taps.last.size()), !minimum, shape.back(), row);
      return true;
    });
    return true;
  });
}

// A network that brings the number of rank `rank` to its place, without the
// steps that do not matter for it.
std::vector<Compare> network(int n, int rank) {
  std::vector<Compare> all;
  if (n == 9 && rank == 4) {
    for (const auto& [a, b] : {std::pair{1, 2}, {4, 5}, {7, 8}, {0, 1}, {3, 4}, {6, 7}, {1, 2}, {4, 5}, {7, 8}, {0, 3},
                               {5, 8}, {4, 7}, {3, 6}, {1, 4}, {2, 5}, {4, 7}, {4, 2}, {6, 4}, {4, 2}})
      all.push_back({a, b, Step::both});
  } else {  // Batcher's merge exchange
    int top = 1;
    while (2 * top < n) top *= 2;
    for (int p = top; p > 0; p /= 2)
      for (int q = top, r = 0, d = p;; d = q - p, q /= 2, r = p) {
        for (int i = 0; i < n - d; ++i)
          if ((i & p) == r) all.push_back({i, i + d, Step::both});
        if (q == p) break;
      }
  }
  std::vector<bool> needed(static_cast<std::size_t>(n), false);
  needed[static_cast<std::size_t>(rank)] = true;
  std::vector<Compare> kept;
  for (auto s = all.rbegin(); s != all.rend(); ++s) {
    const bool low = needed[static_cast<std::size_t>(s->a)], high = needed[static_cast<std::size_t>(s->b)];
    if (!low && !high) continue;
    kept.push_back({s->a, s->b, low && high ? Step::both : low ? Step::low : Step::high});
    needed[static_cast<std::size_t>(s->a)] = needed[static_cast<std::size_t>(s->b)] = true;
  }
  std::reverse(kept.begin(), kept.end());
  return kept;
}

// The number of a rank as scipy finds it. With NaN, or zeros of both signs, it
// depends on the way there.
double select(double* v, i64 low, i64 high, i64 rank) {
  while (low != high) {
    const double x = v[low];
    i64 i = low - 1, j = high + 1;
    for (;;) {
      do --j; while (v[j] > x);
      do ++i; while (v[i] < x);
      if (i >= j) break;
      std::swap(v[i], v[j]);
    }
    const i64 left = j - low + 1;
    if (rank < left) {
      high = j;
    } else {
      rank -= left;
      low = j + 1;
    }
  }
  return v[low];
}

// `strict`: only scipy.ndimage's own way of selecting is at hand for odd
// numbers; without it they end the call.
bool rank(const py::array& x, i64 rank, const Flags& footprint, py::array& out, int mode, double value, const std::vector<i64>& origins,
          bool own_way) {
  if (!with_footprint(x, footprint, out, mode) || static_cast<i64>(origins.size()) != x.ndim()) return false;
  const auto shape = shape_of(x);
  const Taps2 taps(used_of(footprint), shape_of(footprint), origins);
  const i64 many = static_cast<i64>(taps.last.size());
  if (many < 2 || many > kMostRanked || rank < 0 || rank >= many) return false;
  const auto steps = network(static_cast<int>(many), static_cast<int>(rank));
  std::atomic<bool> failed{false};
  const bool done = typed(x, out, [&](auto zero) {
    using T = decltype(zero);
    const auto* from = static_cast<const T*>(x.data());
    auto* to = static_cast<T*>(out.mutable_data());
    py::gil_scoped_release nogil;
    const i64 n = shape.back();
    each_row(from, to, shape, taps, mode, static_cast<T>(value), true, [&](const T* const* tap, i64, T* row, bool odd) {
      if (odd) {
        if (!own_way) failed = true;
        if (failed) return false;
        double v[kMostRanked];
        for (i64 j = 0; j < n; ++j) {
          for (i64 k = 0; k < many; ++k) v[k] = static_cast<double>(tap[k][j]);
          row[j] = static_cast<T>(select(v, 0, many - 1, rank));
        }
        return true;
      }
      const T* at[kMostRanked];
      T last[kStrip];
      const auto strip = [&](i64 j, T* made) {
        for (i64 k = 0; k < many; ++k) at[k] = tap[k] + j;
        of<T>().ranked(at, many, steps.data(), static_cast<i64>(steps.size()), static_cast<int>(rank), made);
      };
      if (n < kStrip) {  // too short for a strip
        T held[kMostRanked][kStrip];
        for (i64 k = 0; k < many; ++k) {
          for (i64 j = 0; j < kStrip; ++j) held[k][j] = tap[k][std::min(j, n - 1)];
          at[k] = held[k];
        }
        of<T>().ranked(at, many, steps.data(), static_cast<i64>(steps.size()), static_cast<int>(rank), last);
        std::memcpy(row, last, static_cast<std::size_t>(n) * sizeof(T));
        return true;
      }
      i64 j = 0;
      for (; j + kStrip <= n; j += kStrip) strip(j, row + j);
      if (j < n) strip(n - kStrip, row + n - kStrip);
      return true;
    });
    return true;
  });
  return done && !failed;
}

// One pass of binary erosion, or of dilation with `invert`. Returns whether
// the image changed, or None if left undone.
py::object erosion(const py::array& x, const Flags& structure, const py::object& mask, py::array& out, int border,
                   const std::vector<i64>& origins, bool invert) {
  const auto is_bool = [](const py::array& a) { return a.dtype().kind() == 'b'; };
  if (!is_bool(x) || !is_bool(out) || !with_footprint(x, structure, out, kConstant) || static_cast<i64>(origins.size()) != x.ndim())
    return py::none();
  py::array masked;
  if (!mask.is_none()) {
    masked = mask.cast<py::array>();
    if (!is_bool(masked) || !alike(masked, out) || overlap(masked, out)) return py::none();
  }
  const auto shape = shape_of(x);
  const Taps2 taps(used_of(structure), shape_of(structure), origins);
  if (taps.last.empty()) return py::none();
  const auto* from = static_cast<const std::uint8_t*>(x.data());
  const auto* only = mask.is_none() ? nullptr : static_cast<const std::uint8_t*>(masked.data());
  auto* to = static_cast<std::uint8_t*>(out.mutable_data());
  std::atomic<bool> changed{false};
  {
    py::gil_scoped_release nogil;
    const i64 n = shape.back();
    each_row(from, to, shape, taps, kConstant, static_cast<std::uint8_t>(border != 0), false,
             [&](const std::uint8_t* const* tap, i64 r, std::uint8_t* row, bool) {
               if (loops().bytes(tap, static_cast<i64>(taps.last.size()), invert, from + r * n, only ? only + r * n : nullptr, n, row))
                 changed.store(true, std::memory_order_relaxed);
               return true;
             });
  }
  return py::bool_(changed);
}

// ---- Interpolation ---------------------------------------------------------

// Where a coordinate past the edges is looked for, in scipy's arithmetic;
// -1 for nowhere.
double mapped(double in, i64 length, int mode) {
  const auto whole = [](double x) { return static_cast<double>(static_cast<i64>(x)); };
  if (!(in < 0 || in > static_cast<double>(length - 1))) return in;
  const auto n = static_cast<double>(length);
  switch (mode) {
    case kConstant: return -1;
    case kNearest: return in < 0 ? 0 : n - 1;
    default: break;
  }
  if (length <= 1) return 0;
  if (in < 0) {
    switch (mode) {
      case kMirror: {
        const double period = 2 * n - 2;
        in = period * whole(-in / period) + in;
        return in <= 1 - n ? in + period : -in;
      }
      case kReflect: {
        const double period = 2 * n;
        if (in < -period) in = period * whole(-in / period) + in;
        return in < -n ? in + period : (in > -1e-15 ? 1e-15 : -in) - 1;
      }
      case kWrap: return in + (n - 1) * (whole(-in / (n - 1)) + 1);
      default: return in + n * (whole((-1 - in) / n) + 1);  // kGridWrap
    }
  }
  switch (mode) {
    case kMirror: {
      const double period = 2 * n - 2;
      in -= period * whole(in / period);
      return in >= n ? period - in : in;
    }
    case kReflect: {
      const double period = 2 * n;
      in -= period * whole(in / period);
      return in >= n ? period - in - 1 : in;
    }
    case kWrap: return in - (n - 1) * whole(in / (n - 1));
    default: return in - n * whole(in / n);
  }
}

void weigh(double at, int order, double* w) {
  const double x = at - std::floor(at);
  if (order == 1) {
    w[0] = 1.0 - x;
    w[1] = 1.0 - w[0];
    return;
  }
  const double z = 1.0 - x;
  w[1] = (x * x * (x - 2.0) * 3.0 + 4.0) / 6.0;
  w[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
  w[0] = z * z * z / 6.0;
  w[3] = 1.0 - w[0] - w[1] - w[2];
}

struct Transform {
  int axes, order, mode;
  i64 shape[kMostAxes], step[kMostAxes];
  double value;

  // Coordinates that scipy turns into whole numbers too large for their type.
  bool is_wild(double at) const { return std::isnan(at) ? mode == kNearest : std::fabs(at) > 1e15; }

  // The taps of coordinate `at` on axis a; false where the value is that of
  // the outside.
  bool taps(double at, int a, i64* place, double* w) const {
    if (mode != kNearest) at = mapped(at, shape[a], mode);
    if (!(at > -1.0) && mode != kNearest) return false;
    const i64 first = static_cast<i64>(std::floor(at)) - order / 2;
    const int edge = mode == kConstant || mode == kWrap ? kMirror : mode;
    for (int t = 0; t <= order; ++t) {
      const i64 i = first + t;
      place[t] = first < 0 || first + order >= shape[a] ? static_cast<i64>(mapped(static_cast<double>(i), shape[a], edge)) : i;
    }
    weigh(at, order, w);
    return true;
  }

  // The sum over all taps, the last axis fastest.
  template <class T>
  double sum(const T* image, const i64 (*place)[4], const double (*w)[4]) const {
    double total = 0.0;
    const int many = order + 1;
    for (int r = 0; r < many; ++r)
      for (int m = 0; m < many; ++m) {
        if (axes == 2) {
          total += static_cast<double>(image[place[0][r] * step[0] + place[1][m]]) * w[0][r] * w[1][m];
          continue;
        }
        for (int s = 0; s < many; ++s)
          total += static_cast<double>(image[place[0][r] * step[0] + place[1][m] * step[1] + place[2][s]]) * w[0][r] * w[1][m] * w[2][s];
      }
    return total;
  }

  template <class T>
  double point(const T* image, const double* at) const {
    i64 place[kMostAxes][4];
    double w[kMostAxes][4];
    for (int a = 0; a < axes; ++a)
      if (!taps(at[a], a, place[a], w[a])) return value;
    return sum(image, place, w);
  }
};

// f(T{}) for the type of x where the results are of that type too, or are
// rounded to float in the end.
template <class F>
bool typed_from(const py::array& x, const py::array& out, F&& f) {
  if (is_type<double>(x) && (is_type<double>(out) || is_type<float>(out))) return f(double{});
  if (is_type<float>(x) && is_type<float>(out)) return f(float{});
  return false;
}
template <class T>
class RowTo {
 public:
  RowTo(py::array& out, void* data, i64 n, bool past) : narrow_(out.itemsize() != static_cast<py::ssize_t>(sizeof(T))), data_(data), made_(n, past || narrow_), row_(narrow_ ? made_.at(nullptr) : nullptr) {}
  T* at(i64 first) const { return narrow_ ? row_ : made_.at(static_cast<T*>(data_) + first); }
  void done(i64 first, i64 count) const {
    if (!narrow_) return made_.done(static_cast<T*>(data_) + first);
    float* to = static_cast<float*>(data_) + first;
    for (i64 k = 0; k < count; ++k) to[k] = static_cast<float>(row_[k]);
  }

 private:
  bool narrow_;
  void* data_;
  RowOut<T> made_;
  T* row_;
};

bool prepare(Transform& t, const py::array& x, const py::array& out, int order, int mode, double value) {
  if (!plain(x) || !plain(out) || !out.writeable() || overlap(x, out)) return false;
  if (x.ndim() < 2 || x.ndim() > kMostAxes || (order != 1 && order != 3) || mode < 0 || mode > kGridWrap) return false;
  t.axes = static_cast<int>(x.ndim());
  t.order = order;
  t.mode = mode;
  t.value = value;
  i64 step = 1;
  for (int a = t.axes; a-- > 0; step *= t.shape[a]) {
    t.shape[a] = x.shape(a);
    t.step[a] = step;
    if (t.shape[a] > std::numeric_limits<std::int32_t>::max() / 2) return false;
  }
  return true;
}

using Doubles = py::array_t<double, py::array::c_style>;

// Asks for the numbers around the next points, which may lie anywhere in an
// image larger than the caches.
template <class T>
void ahead(const Transform& t, const T* image, const Places& p, i64 n) {
#if defined(__GNUC__)
  i64 size = static_cast<i64>(sizeof(T));
  for (int a = 0; a < t.axes; ++a) size *= t.shape[a];
  if (size < i64{1} << 18) return;
  for (i64 j = 0; j < n; ++j) {
    i64 at = 0;
    bool inside = true;
    for (int a = 0; a < t.axes; ++a) {
      const double x = p.at[a][j] + p.pad;
      inside = inside && x >= 1 && x < static_cast<double>(t.shape[a] - 2);
      if (inside) at += static_cast<i64>(x) * t.step[a];
    }
    if (!inside) continue;
    for (int r = 0; r <= t.order; ++r) __builtin_prefetch(image + at + (r - t.order / 2) * t.step[t.axes - 2]);
  }
#endif
}

// coordinates (axes, ...) for each point, or matrix (axes, output axes) and shift.
bool transform(const py::array& x, const py::object& matrix, const py::object& shift, const py::object& coordinates, py::array& out, int order,
               int mode, double value, int pad) {
  Transform t;
  if (!prepare(t, x, out, order, mode, value)) return false;
  Places all{};
  all.pad = pad;
  const int last = static_cast<int>(out.ndim()) - 1;
  i64 n = last >= 0 ? out.shape(last) : 1;
  i64 rows = out.size() / n;
  Doubles m, s, c;
  if (!coordinates.is_none()) {
    const auto given = coordinates.cast<py::array>();
    if (!is_type<double>(given) || !plain(given) || given.size() != out.size() * t.axes || overlap(given, out)) return false;
    c = given.cast<Doubles>();
    n = 256;  // points that are looked up ahead of their turn
    rows = (out.size() + n - 1) / n;
  } else {
    m = matrix.cast<Doubles>();
    s = shift.cast<Doubles>();
    if (m.ndim() != 2 || m.shape(0) != t.axes || m.shape(1) != out.ndim() || s.size() != t.axes) return false;
  }
  const i64 size = out.size(), width = out.ndim();
  return typed_from(x, out, [&](auto zero) {
    using T = decltype(zero);
    const auto* from = static_cast<const T*>(x.data());
    void* to = out.mutable_data();
    std::vector<i64> shape = shape_of(out);
    py::gil_scoped_release nogil;
    const bool past = c.size() == 0 && goes_past(size * static_cast<i64>(sizeof(T)) * 2);
    std::atomic<bool> wild{false};
    ranges(rows, parts(rows, size * (order == 3 ? 4 : 1)), [&](i64 lo, i64 hi) {
      const RowTo<T> made(out, to, n, past);
      Places p = all;
      for (i64 r = lo; r < hi && !wild; ++r) {
        const i64 count = std::min(n, size - r * n);
        if (c.size()) {
          for (int a = 0; a < t.axes; ++a) p.at[a] = c.data() + a * size + r * n;
          ahead(t, from, p, count);
        } else {
          i64 at[32], rest = r;
          for (i64 a = width - 1; a-- > 0; rest /= shape[static_cast<std::size_t>(a)]) at[a] = rest % shape[static_cast<std::size_t>(a)];
          for (int a = 0; a < t.axes; ++a) {
            const double* by = m.data() + a * width;
            p.start[a] = s.data()[a];
            for (i64 k = 0; k + 1 < width; ++k) p.start[a] += static_cast<double>(at[k]) * by[k];
            p.step[a] = by[width - 1];
          }
        }
        T* row = made.at(r * n);
        for (i64 j = 0; j < count;) {
          j = of<T>().affine(from, t.shape, t.step, t.axes, order, p, j, count, row);
          for (const i64 end = std::min(j + 4, count); j < end; ++j) {
            double at[kMostAxes];
            for (int a = 0; a < t.axes; ++a) {
              at[a] = (p.at[a] ? p.at[a][j] : p.start[a] + static_cast<double>(j) * p.step[a]) + p.pad;
              if (t.is_wild(at[a])) wild = true;
            }
            if (wild) return;
            row[j] = static_cast<T>(t.point(from, at));
          }
        }
        made.done(r * n, count);
      }
    });
    return !wild;
  });
}

bool zoom(const py::array& x, const py::object& zooms, const py::object& shifts, py::array& out, int order, int mode, double value, int pad,
          bool grid) {
  Transform t;
  if (!prepare(t, x, out, order, mode, value) || out.ndim() != x.ndim()) return false;
  const bool has_zoom = !zooms.is_none(), has_shift = !shifts.is_none();
  const Doubles z = has_zoom ? zooms.cast<Doubles>() : Doubles(), s = has_shift ? shifts.cast<Doubles>() : Doubles();
  if ((has_zoom && z.size() != t.axes) || (has_shift && s.size() != t.axes)) return false;
  // Every axis has its own coordinates, so their taps are worked out once.
  struct Axis {
    i64 count;
    std::vector<i64> place;      // [k * 4 + t]
    std::vector<double> weight;  // [k * 4 + t]
    std::vector<char> outside;
  } axis[kMostAxes];
  for (int a = 0; a < t.axes; ++a) {
    Axis& of_axis = axis[a];
    const i64 count = of_axis.count = out.shape(a);
    of_axis.place.resize(static_cast<std::size_t>(count * 4));
    of_axis.weight.resize(static_cast<std::size_t>(count * 4));
    of_axis.outside.resize(static_cast<std::size_t>(count));
    for (i64 k = 0; k < count; ++k) {
      auto at = static_cast<double>(k);
      if (has_shift) at += s.data()[a];
      if (has_zoom) {
        if (grid) {
          at += 0.5;
          at *= z.data()[a];
          at -= 0.5;
        } else {
          at *= z.data()[a];
        }
      }
      at += static_cast<double>(pad);
      if (t.is_wild(at)) return false;
      of_axis.outside[static_cast<std::size_t>(k)] = !t.taps(at, a, &of_axis.place[static_cast<std::size_t>(k * 4)], &of_axis.weight[static_cast<std::size_t>(k * 4)]);
    }
  }
  const Axis& line = axis[t.axes - 1];
  const i64 n = line.count, rows = out.size() / n;
  const int many = order + 1;
  // For the loops: the taps of the last axis by tap, and a first tap that is
  // out of range where they are not next to each other.
  std::vector<i64> first(static_cast<std::size_t>(n));
  std::vector<double> weight(static_cast<std::size_t>(n * many));
  for (i64 k = 0; k < n; ++k) {
    const i64* place = &line.place[static_cast<std::size_t>(k * 4)];
    bool apart = line.outside[static_cast<std::size_t>(k)] != 0;
    for (int i = 0; i < many; ++i) {
      apart = apart || place[i] != place[0] + i;
      weight[static_cast<std::size_t>(i * n + k)] = line.weight[static_cast<std::size_t>(k * 4 + i)];
    }
    first[static_cast<std::size_t>(k)] = apart ? -1 : place[0];
  }
  const Taps taps{first.data(), weight.data(), n};
  return typed_from(x, out, [&](auto zero) {
    using T = decltype(zero);
    const auto* from = static_cast<const T*>(x.data());
    void* to = out.mutable_data();
    py::gil_scoped_release nogil;
    const i64 size = rows * n;
    const bool past = goes_past((size + x.size()) * static_cast<i64>(sizeof(T)));
    ranges(rows, parts(rows, size * (order == 3 ? 4 : 1)), [&](i64 lo, i64 hi) {
      const RowTo<T> made(out, to, n, past);
      for (i64 r = lo; r < hi; ++r) {
        i64 at[2] = {r, 0};
        if (t.axes == 3) at[0] = r / axis[1].count, at[1] = r % axis[1].count;
        T* row = made.at(r * n);
        i64 place[kMostAxes][4];
        double w[kMostAxes][4];
        bool outside = false;
        for (int a = 0; a + 1 < t.axes; ++a) {
          outside = outside || axis[a].outside[static_cast<std::size_t>(at[a])];
          std::memcpy(place[a], &axis[a].place[static_cast<std::size_t>(at[a] * 4)], sizeof place[a]);
          std::memcpy(w[a], &axis[a].weight[static_cast<std::size_t>(at[a] * 4)], sizeof w[a]);
        }
        if (outside) {
          std::fill_n(row, n, static_cast<T>(value));
          made.done(r * n, n);
          continue;
        }
        i64 starts[16], count = 0;
        double each[32];
        for (int i = 0; i < many; ++i) {
          if (t.axes == 2) {
            starts[count] = place[0][i] * t.step[0];
            each[count++] = w[0][i];
            continue;
          }
          for (int k = 0; k < many; ++k) {
            starts[count] = place[0][i] * t.step[0] + place[1][k] * t.step[1];
            each[2 * count] = w[0][i];
            each[2 * count++ + 1] = w[1][k];
          }
        }
        for (i64 j = 0; j < n;) {
          j = of<T>().zoomed(from, t.shape[t.axes - 1], t.axes, order, starts, each, count, taps, j, n, row);
          for (const i64 end = std::min(j + 4, n); j < end; ++j) {
            if (line.outside[static_cast<std::size_t>(j)]) {
              row[j] = static_cast<T>(value);
              continue;
            }
            std::memcpy(place[t.axes - 1], &line.place[static_cast<std::size_t>(j * 4)], sizeof place[0]);
            std::memcpy(w[t.axes - 1], &line.weight[static_cast<std::size_t>(j * 4)], sizeof w[0]);
            row[j] = static_cast<T>(t.sum(from, place, w));
          }
        }
        made.done(r * n, n);
      }
    });
    return true;
  });
}

}  // namespace

void add_image(py::module_& m) {
  m.def("image_filter1d", &filter1d);
  m.def("image_filter_both", &filter_both);
  m.def("image_spline1d", &spline1d);
  m.def("image_correlate", &correlate);
  m.def("image_extreme", &extreme);
  m.def("image_rank", &rank);
  m.def("image_erosion", &erosion);
  m.def("image_transform", &transform);
  m.def("image_zoom", &zoom);
  m.def("image_loops", [] { return loops().name; });
}

}  // namespace turbosci

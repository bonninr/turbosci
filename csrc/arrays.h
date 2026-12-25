// What the modules share: looking at numpy's arrays, room for results, and
// blocks of lines side by side.
#pragma once

#include <pybind11/numpy.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#include "image_loops.h"
#include "pool.h"

namespace turbosci {

namespace py = pybind11;

template <class T>
const ImageLoops<T>& of() {
  if constexpr (sizeof(T) == 8) return loops().d;
  else return loops().f;
}

template <class T>
std::unique_ptr<T[]> room(i64 n) {
  return std::make_unique_for_overwrite<T[]>(static_cast<std::size_t>(n));
}

template <class T>
bool is_type(const py::array& x) {
  return x.dtype().kind() == 'f' && x.itemsize() == sizeof(T) && x.dtype().byteorder() != '>' && x.dtype().byteorder() != '!';
}

inline bool plain(const py::array& x) {
  return (x.flags() & py::array::c_style) && (x.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_) && x.size() > 0;
}

// memcpy for parts of a few pages. There the C library may use the processor's
// own instruction for copies, which takes ten times as long on some AMD
// processors if the two places are a few bytes from being aligned alike.
inline void copy_bytes(void* to, const void* from, std::size_t bytes) {
#if defined(__SSE2__) || defined(_M_X64)
  constexpr std::size_t kLine = 64, kFew = 2048, kMany = std::size_t{1} << 20;
  const auto apart = reinterpret_cast<std::uintptr_t>(to) - reinterpret_cast<std::uintptr_t>(from);
  if (bytes >= kFew && bytes < kMany && apart % 32) {
    auto* t = static_cast<char*>(to);
    const auto* f = static_cast<const char*>(from);
    const auto head = static_cast<std::size_t>(-reinterpret_cast<std::intptr_t>(t) & 63);
    for (std::size_t i = 0; i < kLine; i += 16) _mm_storeu_si128(reinterpret_cast<__m128i*>(t + i), _mm_loadu_si128(reinterpret_cast<const __m128i*>(f + i)));
    t += head, f += head, bytes -= head;
    for (; bytes >= kLine; bytes -= kLine, t += kLine, f += kLine) {
      const auto* v = reinterpret_cast<const __m128i*>(f);
      const __m128i a = _mm_loadu_si128(v), b = _mm_loadu_si128(v + 1), c = _mm_loadu_si128(v + 2), d = _mm_loadu_si128(v + 3);
      auto* o = reinterpret_cast<__m128i*>(t);
      _mm_store_si128(o, a);
      _mm_store_si128(o + 1, b);
      _mm_store_si128(o + 2, c);
      _mm_store_si128(o + 3, d);
    }
    std::memcpy(t, f, bytes);
    return;
  }
#endif
  std::memcpy(to, from, bytes);
}
template <class T>
void copy_numbers(const T* from, i64 n, T* to) {
  if (n > 0) copy_bytes(to, from, static_cast<std::size_t>(n) * sizeof(T));
}

// Whether results of this many bytes should go past the caches.
inline i64& stream_from() {  // tests set it, to have both ways looked at
  static i64 bytes = static_cast<i64>(api().cache_size());
  return bytes;
}
inline bool goes_past(i64 bytes) { return bytes >= stream_from(); }

// n results to their place, past the caches.
template <class T>
void put_past(const T* row, i64 n, T* out) {
  auto* to = reinterpret_cast<char*>(out);
  const auto* from = reinterpret_cast<const char*>(row);
  const i64 bytes = n * static_cast<i64>(sizeof(T)), head = std::min<i64>(bytes, -reinterpret_cast<std::intptr_t>(to) & 63);
  std::memcpy(to, from, static_cast<std::size_t>(head));
  loops().stream(to + head, from + head, bytes - head);
}

// A row of results: worked out in the first cache, then put in its place.
template <class T>
class RowOut {
 public:
  RowOut(i64 n, bool past) : n_(n), past_(past), row_(past ? room<T>(n) : nullptr) {}
  T* at(T* out) const { return past_ ? row_.get() : out; }
  void done(T* out) const {
    if (past_) put(row_.get(), out);
  }
  void put(const T* row, T* out) const { put_past(row, n_, out); }

 private:
  i64 n_;
  bool past_;
  std::unique_ptr<T[]> row_;
};

// An array seen as lines along one axis.
struct Shape {
  i64 outer = 1, n = 1, inner = 1;
  Shape() = default;
  Shape(const py::array& x, int axis) {
    for (int i = 0; i < x.ndim(); ++i) (i < axis ? outer : i == axis ? n : inner) *= x.shape(i);
  }
  i64 lines() const { return outer * inner; }
  // Lines that are worked on together: next to each other, in full cache lines.
  i64 together() const { return inner == 1 ? kLanes : 4 * kLanes; }
  i64 blocks() const { return inner == 1 ? (outer + kLanes - 1) / kLanes : outer * ((inner + 4 * kLanes - 1) / (4 * kLanes)); }
};

// Numbers `first` ... of the lines of x that block b has, `count` of them,
// kLanes lines side by side in every group: number i of group g is at
// to + (g * length + i - first) * kLanes.
template <class T>
void read_lines(const T* x, const Shape& s, i64 b, double* to, i64 length, i64 first, i64 count) {
  if (s.inner == 1) {
    const T* from[kLanes];
    for (i64 l = 0; l < kLanes; ++l) from[l] = x + std::min(b * kLanes + l, s.outer - 1) * s.n + first;  // the last line again
    of<T>().gather(from, count, to);
    return;
  }
  const i64 width = s.together(), across = (s.inner + width - 1) / width, c = b % across * width, items = std::min(width, s.inner - c);
  const T* from = x + (b / across * s.n + first) * s.inner + c;
  for (i64 i = 0; i < count; ++i, from += s.inner)
    for (i64 g = 0; g * kLanes < items; ++g) {
      double* line = to + (g * length + i) * kLanes;
      const i64 left = std::min(kLanes, items - g * kLanes);
      if (left == kLanes)
        for (i64 l = 0; l < kLanes; ++l) line[l] = static_cast<double>(from[g * kLanes + l]);
      else
        for (i64 l = 0; l < kLanes; ++l) line[l] = l < left ? static_cast<double>(from[g * kLanes + l]) : 0.0;
    }
}
template <class T>
void read_lines(const T* x, const Shape& s, i64 b, double* to, i64 length) {
  read_lines(x, s, b, to, length, 0, s.n);
}

// How many groups block b has.
inline i64 groups(const Shape& s, i64 b) {
  if (s.inner == 1) return 1;
  const i64 width = s.together(), across = (s.inner + width - 1) / width;
  return (std::min(width, s.inner - b % across * width) + kLanes - 1) / kLanes;
}

// The way back for results of the same shape. `spare` has room for `count`
// numbers of kLanes lines, or is the row before it goes past the caches.
template <class T>
void write_lines(const double* from, i64 length, const Shape& s, i64 b, T* x, const RowOut<T>* past, T* spare, i64 first, i64 count) {
  if (s.inner == 1) {
    T* to[kLanes];
    const i64 used = std::min(kLanes, s.outer - b * kLanes);
    for (i64 l = 0; l < kLanes; ++l) to[l] = l < used && !past ? x + (b * kLanes + l) * s.n + first : spare + l * count;
    of<T>().scatter(from, count, to);
    if (past)
      for (i64 l = 0; l < used; ++l) past->put(spare + l * count, x + (b * kLanes + l) * s.n);
    return;
  }
  const i64 width = s.together(), across = (s.inner + width - 1) / width, c = b % across * width, items = std::min(width, s.inner - c);
  T* to = x + (b / across * s.n + first) * s.inner + c;
  for (i64 i = 0; i < count; ++i, to += s.inner)
    for (i64 g = 0; g * kLanes < items; ++g) {
      const double* line = from + (g * length + i) * kLanes;
      const i64 left = std::min(kLanes, items - g * kLanes);
      for (i64 l = 0; l < left; ++l) to[g * kLanes + l] = static_cast<T>(line[l]);
    }
}
template <class T>
void write_lines(const double* from, i64 length, const Shape& s, i64 b, T* x, const RowOut<T>* past, T* spare) {
  write_lines(from, length, s, b, x, past, spare, 0, s.n);
}

// The lines of block b where all lines of s lie next to each other as rows:
// f(group, the numbers of the rows for its lanes, how many there are).
template <class F>
void each_group(const Shape& s, i64 b, F&& f) {
  const i64 width = s.together(), across = (s.inner + width - 1) / width;
  const i64 start = s.inner == 1 ? b * kLanes : b / across * s.inner + b % across * width;
  const i64 end = s.inner == 1 ? s.outer : (b / across + 1) * s.inner;
  for (i64 g = 0; g < groups(s, b); ++g) f(g, start + g * kLanes, std::min(kLanes, end - start - g * kLanes));
}

// Lines of n results each next to the other, whatever the axis of x was.
template <class T>
void write_rows(const double* from, i64 length, i64 n, const Shape& s, i64 b, T* x, const RowOut<T>* past, T* spare, i64 first, i64 count) {
  each_group(s, b, [&](i64 g, i64 row, i64 used) {
    T* to[kLanes];
    for (i64 l = 0; l < kLanes; ++l) to[l] = l < used && !past ? x + (row + l) * n + first : spare + l * count;
    of<T>().scatter(from + g * length * kLanes, count, to);
    if (past)
      for (i64 l = 0; l < used; ++l) past->put(spare + l * count, x + (row + l) * n);
  });
}
template <class T>
void write_rows(const double* from, i64 length, i64 n, const Shape& s, i64 b, T* x, const RowOut<T>* past, T* spare) {
  write_rows(from, length, n, s, b, x, past, spare, 0, n);
}

// And from there.
template <class T>
void read_rows(const T* x, i64 n, const Shape& s, i64 b, double* to, i64 length, i64 first, i64 count) {
  each_group(s, b, [&](i64 g, i64 row, i64 used) {
    const T* from[kLanes];
    for (i64 l = 0; l < kLanes; ++l) from[l] = x + (row + std::min(l, used - 1)) * n + first;
    of<T>().gather(from, count, to + g * length * kLanes);
  });
}

}  // namespace turbosci

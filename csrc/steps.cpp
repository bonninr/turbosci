// The steps that scipy leaves to numpy, on all cores: copies, zeros around a
// signal, and the spectrum of an analytic signal.
#include "steps.h"

#include <bit>
#include <complex>
#include <vector>

#include "arrays.h"
#include "clones.h"
#include "image_loops.h"
#include "pool.h"

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace turbosci {
namespace {

// Items of `size` bytes, or real numbers that become complex.
struct Row {
  i64 size, step;
  bool widen;

  void copy(const char* from, i64 n, char* to) const {
    if (widen) {
      size == 8 ? wide<double>(from, n, to) : wide<float>(from, n, to);
    } else if (step == size) {
      copy_bytes(to, from, static_cast<std::size_t>(n * size));
    } else {
      size == 4 ? apart<float>(from, n, to) : size == 8 ? apart<double>(from, n, to) : apart<std::complex<double>>(from, n, to);
    }
  }

 private:
  template <class T>
  void apart(const char* from, i64 n, char* out) const {
    auto* to = reinterpret_cast<T*>(out);
    for (i64 i = 0; i < n; ++i) to[i] = *reinterpret_cast<const T*>(from + i * step);
  }
  template <class T>
  void wide(const char* from, i64 n, char* out) const {
    auto* to = reinterpret_cast<T*>(out);
    for (i64 i = 0; i < n; ++i) {
      to[2 * i] = *reinterpret_cast<const T*>(from + i * step) + T{0};  // as x + 0j: one zero
      to[2 * i + 1] = T{0};
    }
  }
};

// out = x where both have a place, 0 elsewhere. Real numbers may become complex.
bool fill(py::array& out, const py::array& x) {
  const int d = static_cast<int>(x.ndim());
  const char kind = x.dtype().kind(), made = out.dtype().kind();
  const bool widen = kind == 'f' && made == 'c';
  if (d < 1 || out.ndim() != d || !plain(out) || !out.writeable() || !x.size() || (kind != 'f' && kind != 'c')) return false;
  if (widen ? out.itemsize() != 2 * x.itemsize() : kind != made || out.itemsize() != x.itemsize()) return false;
  if (x.itemsize() > (kind == 'c' ? 16 : 8) || x.itemsize() < 4 || !(x.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_)) return false;
  for (const py::array* a : {&x, &static_cast<const py::array&>(out)})
    if (a->dtype().byteorder() == '>' || a->dtype().byteorder() == '!') return false;
  const i64 n = out.shape(d - 1), used = std::min<i64>(n, x.shape(d - 1)), rows = out.size() / n, item = out.itemsize();
  const Row row{x.itemsize(), x.strides(d - 1), widen};
  const auto* from = static_cast<const char*>(x.data());
  auto* to = static_cast<char*>(out.mutable_data());
  const bool past = goes_past(out.nbytes());
  py::gil_scoped_release nogil;
  // Long rows are cut, so that one row has work for all threads too.
  constexpr i64 kPiece = 1 << 12;
  const i64 across = (n + kPiece - 1) / kPiece, pieces = rows * across;
  ranges(pieces, parts(pieces, out.size()), [&](i64 lo, i64 hi) {
    alignas(64) char held[kPiece * 16];
    for (i64 p = lo; p < hi; ++p) {
      const i64 r = p / across, first = p % across * kPiece, count = std::min(kPiece, n - first);
      const char* place = from;
      bool in = true;
      for (i64 k = d - 1, left = r; k-- > 0;) {
        const i64 at = left % out.shape(k);
        left /= out.shape(k);
        in = in && at < x.shape(k);
        place += at * x.strides(k);
      }
      const i64 here = in ? std::clamp<i64>(used - first, 0, count) : 0;
      char* target = to + (r * n + first) * item;
      char* made_at = past ? held : target;
      if (here) row.copy(place + first * row.step, here, made_at);
      std::memset(made_at + here * item, 0, static_cast<std::size_t>((count - here) * item));
      if (past) put_past(held, count * item, target);
    }
  });
  return true;
}

// Along an axis: numbers 1 ... twice - 1 times 2, those from `none` on 0.
template <class T>
void one_sided_as(T* x, const Shape& s, i64 twice, i64 none) {
  const i64 rows = s.outer * s.n;
  ranges(rows, parts(rows, 2 * rows * s.inner), [&](i64 lo, i64 hi) {
    const auto doubled = [](T* p, i64 count) {
      for (i64 i = 0; i < count; ++i, p += 2) {  // times 2 + 0j, as numpy does it
        const T re = p[0], im = p[1];
        p[0] = re * T{2} - im * T{0};
        p[1] = re * T{0} + im * T{2};
      }
    };
    if (s.inner == 1) {  // rows of the outer axis, cut anywhere
      for (i64 i = lo; i < hi;) {
        const i64 k = i % s.n, end = std::min(hi, i - k + s.n) - (i - k);
        T* line = x + 2 * (i - k);
        if (const i64 a = std::max<i64>(k, 1), b = std::min(end, twice); a < b) doubled(line + 2 * a, b - a);
        if (const i64 a = std::max(k, none); a < end) std::fill(line + 2 * a, line + 2 * end, T{0});
        i += end - k;
      }
      return;
    }
    for (i64 i = lo; i < hi; ++i) {
      T* row = x + 2 * i * s.inner;
      const i64 k = i % s.n;
      if (k >= 1 && k < twice) doubled(row, s.inner);
      else if (k >= none) std::fill(row, row + 2 * s.inner, T{0});
    }
  });
}

bool one_sided(py::array& x, int axis, i64 twice, i64 none) {
  if (!plain(x) || !x.writeable() || x.dtype().kind() != 'c' || axis < 0 || axis >= x.ndim() || twice > none) return false;
  if (x.dtype().byteorder() == '>' || x.dtype().byteorder() == '!' || (x.itemsize() != 8 && x.itemsize() != 16)) return false;
  const Shape s(x, axis);
  void* data = x.mutable_data();
  const bool wide = x.itemsize() == 16;
  py::gil_scoped_release nogil;
  wide ? one_sided_as(static_cast<double*>(data), s, twice, none) : one_sided_as(static_cast<float*>(data), s, twice, none);
  return true;
}

// A matrix of numbers of a kind whose rows lie next to each other.
bool plain_rows(const py::array& x, char kind) {
  const char order = x.dtype().byteorder();
  return x.ndim() == 2 && x.dtype().kind() == kind && order != '>' && order != '!' && x.strides(1) == x.itemsize() && x.strides(0) % x.itemsize() == 0 &&
         (x.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_);
}

// ---- Products --------------------------------------------------------------

// a *= b for complex numbers, n of them. numpy rounds the products once or
// twice, as the processor allows; the caller finds out which.
#if defined(__x86_64__) && defined(__GNUC__)
#define TURBOSCI_FUSED 1
// numpy's loops without FMA. Of two NaN a product keeps the first, and a
// compiler is free to turn it round: hence the instructions by name.
__attribute__((target("sse3"))) void product_twice(double* a, const double* b, i64 n) {
  for (i64 i = 0; i < 2 * n; i += 2) {
    const __m128d x = _mm_loadu_pd(a + i), y = _mm_loadu_pd(b + i);
    __m128d re = _mm_movedup_pd(x), im = _mm_shuffle_pd(y, y, 1);
    __asm__("mulpd %1, %0" : "+x"(re) : "x"(y));
    __asm__("mulpd %1, %0" : "+x"(im) : "x"(_mm_unpackhi_pd(x, x)));
    _mm_storeu_pd(a + i, _mm_addsub_pd(re, im));
  }
}
__attribute__((target("sse3"))) void product_twice(float* a, const float* b, i64 n) {
  i64 i = 0;
  for (; i + 2 <= n; i += 2) {
    const __m128 x = _mm_loadu_ps(a + 2 * i), y = _mm_loadu_ps(b + 2 * i);
    __m128 re = _mm_moveldup_ps(x), im = _mm_shuffle_ps(y, y, 0xb1);
    __asm__("mulps %1, %0" : "+x"(re) : "x"(y));
    __asm__("mulps %1, %0" : "+x"(im) : "x"(_mm_movehdup_ps(x)));
    _mm_storeu_ps(a + 2 * i, _mm_addsub_ps(re, im));
  }
  if (i < n) {
    float held[2][4] = {{a[2 * i], a[2 * i + 1]}, {b[2 * i], b[2 * i + 1]}};
    product_twice(held[0], held[1], 2);
    a[2 * i] = held[0][0], a[2 * i + 1] = held[0][1];
  }
}
__attribute__((target("avx2,fma"))) void product_fused(double* a, const double* b, i64 n) {
  i64 i = 0;
  for (; i + 2 <= n; i += 2) {
    const __m256d x = _mm256_loadu_pd(a + 2 * i), y = _mm256_loadu_pd(b + 2 * i);
    const __m256d im = _mm256_mul_pd(_mm256_permute_pd(x, 15), _mm256_permute_pd(y, 5));
    _mm256_storeu_pd(a + 2 * i, _mm256_fmaddsub_pd(_mm256_movedup_pd(x), y, im));
  }
  if (i < n) {
    const __m128d x = _mm_loadu_pd(a + 2 * i), y = _mm_loadu_pd(b + 2 * i);
    const __m128d im = _mm_mul_pd(_mm_permute_pd(x, 3), _mm_permute_pd(y, 1));
    _mm_storeu_pd(a + 2 * i, _mm_fmaddsub_pd(_mm_movedup_pd(x), y, im));
  }
}
__attribute__((target("avx2,fma"))) void product_fused(float* a, const float* b, i64 n) {
  i64 i = 0;
  for (; i + 4 <= n; i += 4) {
    const __m256 x = _mm256_loadu_ps(a + 2 * i), y = _mm256_loadu_ps(b + 2 * i);
    const __m256 im = _mm256_mul_ps(_mm256_movehdup_ps(x), _mm256_permute_ps(y, 0xb1));
    _mm256_storeu_ps(a + 2 * i, _mm256_fmaddsub_ps(_mm256_moveldup_ps(x), y, im));
  }
  if (i < n) {
    float held[2][8] = {};
    std::copy(a + 2 * i, a + 2 * n, held[0]);
    std::copy(b + 2 * i, b + 2 * n, held[1]);
    product_fused(held[0], held[1], 4);
    std::copy_n(held[0], 2 * (n - i), a + 2 * i);
  }
}
#else
template <class T>
void product_plain(T* a, const T* b, i64 n) {
  for (i64 i = 0; i < 2 * n; i += 2) {
    const T re = a[i], im = a[i + 1];
    a[i] = re * b[i] - im * b[i + 1];
    a[i + 1] = re * b[i + 1] + im * b[i];
  }
}
#endif

template <class T>
void products(T* a, i64 a_step, const T* b, i64 b_step, i64 rows, i64 n, bool fused) {
  constexpr i64 kPiece = 1 << 12;
  const i64 across = (n + kPiece - 1) / kPiece;
  ranges(rows * across, parts(rows * across, 2 * rows * n), [&](i64 lo, i64 hi) {
    for (i64 p = lo; p < hi; ++p) {
      const i64 r = p / across, first = p % across * kPiece, count = std::min(kPiece, n - first);
      T* x = a + r * a_step + 2 * first;
      const T* y = b + r * b_step + 2 * first;
#ifdef TURBOSCI_FUSED
      if (fused) {
        product_fused(x, y, count);
        continue;
      }
#endif
#ifdef TURBOSCI_FUSED
      product_twice(x, y, count);
#else
      product_plain(x, y, count);
#endif
    }
  });
  (void)fused;
}

bool may_fuse() {
#ifdef TURBOSCI_FUSED
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

// a *= b for complex matrices whose rows lie next to each other.
bool product(py::array& a, const py::array& b, bool fused) {
  if (a.ndim() != 2 || b.ndim() != 2 || a.shape(0) != b.shape(0) || a.shape(1) != b.shape(1) || !a.writeable()) return false;
  const i64 item = a.itemsize();
  if ((item != 8 && item != 16) || !plain_rows(a, 'c') || !plain_rows(b, 'c') || b.itemsize() != item) return false;
  if (fused && !may_fuse()) return false;
  void* x = a.mutable_data();
  const void* y = b.data();
  const i64 rows = a.shape(0), n = a.shape(1), half = item / 2, xs = a.strides(0) / half, ys = b.strides(0) / half;
  py::gil_scoped_release nogil;
  if (item == 16) products(static_cast<double*>(x), xs, static_cast<const double*>(y), ys, rows, n, fused);
  else products(static_cast<float*>(x), xs, static_cast<const float*>(y), ys, rows, n, fused);
  return true;
}

template <class T>
void scaled_as(T* out, i64 out_step, const T* x, i64 step, i64 rows, i64 n, T factor, bool past) {
  constexpr i64 kPiece = 1 << 12;
  const i64 across = (n + kPiece - 1) / kPiece;
  ranges(rows * across, parts(rows * across, rows * n), [&](i64 lo, i64 hi) {
    alignas(64) T held[kPiece];
    for (i64 p = lo; p < hi; ++p) {
      const i64 r = p / across, first = p % across * kPiece, count = std::min(kPiece, n - first);
      const T* from = x + r * step + first;
      T* to = out + r * out_step + first;
      T* made = past ? held : to;
      for (i64 i = 0; i < count; ++i) made[i] = from[i] * factor;
      if (past) put_past(held, count, to);
    }
  });
}

// out = x * factor for the first numbers of the first rows of x; out is part of
// an array of `total` bytes.
bool scaled(py::array& out, const py::array& x, double factor, i64 total) {
  if (out.ndim() != 2 || x.ndim() != 2 || out.shape(0) > x.shape(0) || out.shape(1) > x.shape(1) || !out.writeable()) return false;
  const i64 item = out.itemsize();
  if ((item != 4 && item != 8) || !plain_rows(out, 'f') || !plain_rows(x, 'f') || x.itemsize() != item) return false;
  void* to = out.mutable_data();
  const void* from = x.data();
  const bool past = goes_past(total);
  const i64 rows = out.shape(0), n = out.shape(1), ts = out.strides(0) / item, xs = x.strides(0) / item;
  py::gil_scoped_release nogil;
  if (item == 8) scaled_as(static_cast<double*>(to), ts, static_cast<const double*>(from), xs, rows, n, factor, past);
  else scaled_as(static_cast<float*>(to), ts, static_cast<const float*>(from), xs, rows, n, static_cast<float>(factor), past);
  return true;
}

// Bit k: whether x[k - 1] < x[k] >= x[k + 1], for 64 numbers.
TURBO_CLONES std::uint64_t tops(const double* x) {
  std::uint8_t flags[64];
  for (int k = 0; k < 64; ++k) flags[k] = static_cast<std::uint8_t>(x[k - 1] < x[k]) & static_cast<std::uint8_t>(x[k + 1] <= x[k]);
  std::uint64_t bits = 0;
  for (int b = 0; b < 8; ++b) {
    std::uint64_t eight = 0;
    for (int k = 0; k < 8; ++k) eight |= static_cast<std::uint64_t>(flags[8 * b + k]) << (8 * k);
    bits |= (eight * 0x0102040810204080U >> 56) << (8 * b);  // one bit of each byte
  }
  return bits;
}

// The middles, first and last numbers of the maxima of a line, a maximum being
// one or more equal numbers between smaller ones. None if left undone.
py::object local_maxima(const py::array& x) {
  if (x.ndim() != 1 || !is_type<double>(x) || !plain(x)) return py::none();
  const auto* p = static_cast<const double*>(x.data());
  const i64 last = x.size() - 1;
  const auto starts = room<i64>(x.size() / 2 + 1), ends = room<i64>(x.size() / 2 + 1);
  i64 count = 0;
  const auto look = [&](i64 i) {
    i64 after = i + 1;
    while (after < last && p[after] == p[i]) ++after;
    if (p[after] < p[i]) starts[count] = i, ends[count++] = after - 1;
  };
  i64 i = 1;
  for (; i + 64 <= last; i += 64)
    for (std::uint64_t bits = tops(p + i); bits; bits &= bits - 1) look(i + std::countr_zero(bits));
  for (; i < last; ++i)
    if (p[i - 1] < p[i]) look(i);
  py::array_t<std::intptr_t> middle(count), left(count), right(count);
  auto *m = middle.mutable_data(), *l = left.mutable_data(), *r = right.mutable_data();
  for (i64 k = 0; k < count; ++k) m[k] = (starts[k] + ends[k]) / 2, l[k] = starts[k], r[k] = ends[k];
  return py::make_tuple(middle, left, right);
}

}  // namespace

void one_sided_line(double* line, i64 n, i64 twice, i64 none) {
  Shape s;
  s.n = n;
  one_sided_as(line, s, twice, none);
}
bool product_line(double* a, const double* b, i64 n, bool fused) {
  if (fused && !may_fuse()) return false;
  products(a, 0, b, 0, 1, n, fused);
  return true;
}

void add_steps(py::module_& m) {
  m.def("local_maxima", &local_maxima);
  m.def("fill", &fill, py::arg("out").noconvert(), py::arg("x").noconvert());
  m.def("one_sided", &one_sided, py::arg("x").noconvert(), py::arg("axis"), py::arg("twice"), py::arg("none"));
  m.def("product", &product, py::arg("a").noconvert(), py::arg("b").noconvert(), py::arg("fused"));
  m.def("scaled", &scaled, py::arg("out").noconvert(), py::arg("x").noconvert(), py::arg("factor"), py::arg("total"));
}

}  // namespace turbosci

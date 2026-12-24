// The steps that scipy leaves to numpy, on all cores: copies, zeros around a
// signal, and the spectrum of an analytic signal.
#include "steps.h"

#include <complex>
#include <vector>

#include "arrays.h"
#include "image_loops.h"
#include "pool.h"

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
      std::memcpy(to, from, static_cast<std::size_t>(n * size));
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
      if (past) RowOut<char>(count * item, false).put(held, target);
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

}  // namespace

void add_steps(py::module_& m) {
  m.def("fill", &fill, py::arg("out").noconvert(), py::arg("x").noconvert());
  m.def("one_sided", &one_sided, py::arg("x").noconvert(), py::arg("axis"), py::arg("twice"), py::arg("none"));
}

}  // namespace turbosci

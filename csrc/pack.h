// 64 bytes of numbers, worked on together. Included by the files that are
// compiled once per instruction set: everything is in an unnamed namespace, as
// the linker must never swap the version for one processor with another's.
//
// With GCC and Clang these are vector types: two registers with AVX2, four
// with SSE2, SSE4 and NEON. Other compilers get plain arrays.
#pragma once

#include <cstdint>
#include <cstring>

// TURBO_COPY: of a few bytes, always without a call. With _FORTIFY_SOURCE,
// std::memcpy to an array on the stack may be one.
#if defined(__GNUC__)
#define TURBO_INLINE inline __attribute__((always_inline))
#define TURBO_LAMBDA __attribute__((always_inline))
#define TURBO_COPY __builtin_memcpy
#else
#define TURBO_INLINE __forceinline
#define TURBO_LAMBDA
#define TURBO_COPY std::memcpy
#endif

namespace {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u8 = std::uint8_t;

#if defined(__GNUC__)

template <class T>
struct Half {  // 32 bytes
  typedef T type __attribute__((vector_size(32)));
};

template <class T>
struct Pack {
  using R = typename Half<T>::type;
  static constexpr int kItems = 64 / sizeof(T);
  R a, b;

  static TURBO_INLINE Pack load(const T* p) {
    Pack x;
    TURBO_COPY(&x.a, p, 32);
    TURBO_COPY(&x.b, reinterpret_cast<const char*>(p) + 32, 32);
    return x;
  }
  static TURBO_INLINE Pack all(T v) { return {v - R{}, v - R{}}; }  // 0 + v would lose the sign of -0.0
  TURBO_INLINE void store(T* p) const {
    TURBO_COPY(p, &a, 32);
    TURBO_COPY(reinterpret_cast<char*>(p) + 32, &b, 32);
  }
  TURBO_INLINE Pack operator+(const Pack& o) const { return {a + o.a, b + o.b}; }
  TURBO_INLINE Pack operator-(const Pack& o) const { return {a - o.a, b - o.b}; }
  TURBO_INLINE Pack operator*(const Pack& o) const { return {a * o.a, b * o.b}; }
  TURBO_INLINE Pack operator/(const Pack& o) const { return {a / o.a, b / o.b}; }
};

// x < y ? x : y and x > y ? x : y, so y where either is NaN and for zeros.
template <class T>
TURBO_INLINE Pack<T> least(const Pack<T>& x, const Pack<T>& y) {
  return {x.a < y.a ? x.a : y.a, x.b < y.b ? x.b : y.b};
}
template <class T>
TURBO_INLINE Pack<T> most(const Pack<T>& x, const Pack<T>& y) {
  return {x.a > y.a ? x.a : y.a, x.b > y.b ? x.b : y.b};
}

using Real = Pack<double>;

// Eight numbers as doubles, and back.
TURBO_INLINE Real load8(const double* p) { return Real::load(p); }
TURBO_INLINE Real load8(const float* p) {
  typedef float Four __attribute__((vector_size(16)));
  Four a, b;
  TURBO_COPY(&a, p, 16);
  TURBO_COPY(&b, p + 4, 16);
  return {__builtin_convertvector(a, Real::R), __builtin_convertvector(b, Real::R)};
}
TURBO_INLINE void store8(const Real& x, double* p) { x.store(p); }
TURBO_INLINE void store8(const Real& x, float* p) {
  typedef float Four __attribute__((vector_size(16)));
  const Four a = __builtin_convertvector(x.a, Four), b = __builtin_convertvector(x.b, Four);
  TURBO_COPY(p, &a, 16);
  TURBO_COPY(p + 4, &b, 16);
}

#else

template <class T>
struct Pack {
  static constexpr int kItems = 64 / sizeof(T);
  T v[kItems];

  template <class F>
  static TURBO_INLINE Pack each(F&& f) {
    Pack x;
    for (int i = 0; i < kItems; ++i) x.v[i] = f(i);
    return x;
  }
  static Pack load(const T* p) {
    Pack x;
    TURBO_COPY(x.v, p, 64);
    return x;
  }
  static Pack all(T value) {
    return each([&](int) { return value; });
  }
  void store(T* p) const { TURBO_COPY(p, v, 64); }
  Pack operator+(const Pack& o) const { return each([&](int i) { return static_cast<T>(v[i] + o.v[i]); }); }
  Pack operator-(const Pack& o) const { return each([&](int i) { return static_cast<T>(v[i] - o.v[i]); }); }
  Pack operator*(const Pack& o) const { return each([&](int i) { return static_cast<T>(v[i] * o.v[i]); }); }
  Pack operator/(const Pack& o) const { return each([&](int i) { return static_cast<T>(v[i] / o.v[i]); }); }
};

template <class T>
Pack<T> least(const Pack<T>& x, const Pack<T>& y) {
  return Pack<T>::each([&](int i) { return x.v[i] < y.v[i] ? x.v[i] : y.v[i]; });
}
template <class T>
Pack<T> most(const Pack<T>& x, const Pack<T>& y) {
  return Pack<T>::each([&](int i) { return x.v[i] > y.v[i] ? x.v[i] : y.v[i]; });
}

using Real = Pack<double>;

template <class T>
Real load8(const T* p) {
  return Real::each([&](int i) { return static_cast<double>(p[i]); });
}
template <class T>
void store8(const Real& x, T* p) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<T>(x.v[i]);
}

#endif

}  // namespace

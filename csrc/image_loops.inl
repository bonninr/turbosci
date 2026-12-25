// See image_loops.h. TURBOSCI_LOOPS is the name of the table to define.
#include <utility>

#include "image_loops.h"
#include "pack.h"
#include "fourier_loops.inl"

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace turbosci {
namespace {

// f(j, items) for whole packs, and once more for the last ones, which may
// overlap those before; short(j) for each number if there is no whole pack.
template <i64 kItems, class F, class Short>
TURBO_INLINE void packs(i64 n, F&& f, Short&& one) {
  if (n < kItems) {
    for (i64 j = 0; j < n; ++j) one(j);
    return;
  }
  i64 j = 0;
  for (; j + kItems <= n; j += kItems) f(j);
  if (j < n) f(n - kItems);
}

template <class T, int kSymmetric>
TURBO_INLINE void correlate_as(const T* const* p, const double* w, i64 size1, i64 size2, i64 n, T* out) {
  const T* const* mid = p + size1;
  const double* wm = w + size1;
  const auto sum = [&](auto read, auto all) TURBO_LAMBDA {
    if constexpr (kSymmetric == 0) {
      auto s = read(mid[size2]) * all(wm[size2]);
      for (i64 k = -size1; k < size2; ++k) s = s + read(mid[k]) * all(wm[k]);
      return s;
    } else {
      auto s = read(mid[0]) * all(wm[0]);
      for (i64 k = -size1; k < 0; ++k) {
        if constexpr (kSymmetric > 0) s = s + (read(mid[k]) + read(mid[-k])) * all(wm[k]);
        else s = s + (read(mid[k]) - read(mid[-k])) * all(wm[k]);
      }
      return s;
    }
  };
  packs<8>(
      n,
      [&](i64 j) TURBO_LAMBDA {
        store8(sum([&](const T* x) TURBO_LAMBDA { return load8(x + j); }, [](double v) TURBO_LAMBDA { return Real::all(v); }), out + j);
      },
      [&](i64 j) TURBO_LAMBDA {
        out[j] = static_cast<T>(sum([&](const T* x) TURBO_LAMBDA { return static_cast<double>(x[j]); }, [](double v) TURBO_LAMBDA { return v; }));
      });
}

template <class T>
void correlate1d(const T* const* p, const double* w, i64 size1, i64 size2, int symmetric, i64 n, T* out) {
  if (symmetric > 0) correlate_as<T, 1>(p, w, size1, size2, n, out);
  else if (symmetric < 0) correlate_as<T, -1>(p, w, size1, size2, n, out);
  else correlate_as<T, 0>(p, w, size1, size2, n, out);
}

template <class T>
void weighted(const double* const* p, const double* w, i64 count, i64 n, T* out) {
  packs<16>(
      n,
      [&](i64 j) TURBO_LAMBDA {
        Real a = Real::all(0.0), b = a;
        for (i64 k = 0; k < count; ++k) {
          const Real by = Real::all(w[k]);
          a = a + by * Real::load(p[k] + j);
          b = b + by * Real::load(p[k] + j + 8);
        }
        store8(a, out + j);
        store8(b, out + j + 8);
      },
      [&](i64 j) TURBO_LAMBDA {
        double s = 0.0;
        for (i64 k = 0; k < count; ++k) s += w[k] * p[k][j];
        out[j] = static_cast<T>(s);
      });
}

template <bool kHighest, class V>
TURBO_INLINE V better(const V& x, const V& y) {  // y of equal ones
  if constexpr (kHighest) return most(x, y);
  else return least(x, y);
}
template <bool kHighest, class T>
TURBO_INLINE T better1(T x, T y) {
  if constexpr (kHighest) return x > y ? x : y;
  else return x < y ? x : y;
}

template <bool kHighest, class T>
TURBO_INLINE void extreme_as(const T* const* p, const double* add, i64 count, i64 n, T* out) {
  using P = Pack<T>;
  packs<P::kItems>(
      n,
      [&](i64 j) TURBO_LAMBDA {
        P best = P::load(p[0] + j);
        if (add) best = best + P::all(static_cast<T>(add[0]));
        for (i64 k = 1; k < count; ++k) {
          P x = P::load(p[k] + j);
          if (add) x = x + P::all(static_cast<T>(add[k]));
          best = better<kHighest>(x, best);
        }
        best.store(out + j);
      },
      [&](i64 j) TURBO_LAMBDA {
        const auto at = [&](i64 k) TURBO_LAMBDA { return add ? static_cast<T>(p[k][j] + static_cast<T>(add[k])) : p[k][j]; };
        T best = at(0);
        for (i64 k = 1; k < count; ++k) best = better1<kHighest>(at(k), best);
        out[j] = best;
      });
}

template <class T>
void extreme(const T* const* p, const double* add, i64 count, bool highest, i64 n, T* out) {
  if (highest) extreme_as<true>(p, add, count, n, out);
  else extreme_as<false>(p, add, count, n, out);
}

template <bool kHighest, class T>
TURBO_INLINE void window_as(const T* const* p, i64 count, i64 n, T* out) {
  using P = Pack<T>;
  packs<P::kItems>(
      n,
      [&](i64 j) TURBO_LAMBDA {
        P best = P::load(p[0] + j);
        for (i64 k = 1; k < count; ++k) best = better<kHighest>(best, P::load(p[k] + j));
        best.store(out + j);
      },
      [&](i64 j) TURBO_LAMBDA {
        T best = p[0][j];
        for (i64 k = 1; k < count; ++k) best = better1<kHighest>(best, p[k][j]);
        out[j] = best;
      });
}

template <class T>
void window(const T* const* p, i64 count, bool highest, i64 n, T* out) {
  if (highest) window_as<true>(p, count, n, out);
  else window_as<false>(p, count, n, out);
}

template <bool kHighest, class T>
TURBO_INLINE void doubled_as(T* line, i64 step, i64 n) {
  using P = Pack<T>;
  i64 i = 0;
  for (; i + P::kItems <= n; i += P::kItems)  // reads both before it writes
    better<kHighest>(P::load(line + i), P::load(line + i + step)).store(line + i);
  for (; i < n; ++i) line[i] = better1<kHighest>(line[i], line[i + step]);
}

template <class T>
void doubled(T* line, i64 step, bool highest, i64 n) {
  if (highest) doubled_as<true>(line, step, n);
  else doubled_as<false>(line, step, n);
}

template <class T>
bool has_nan(const T* x, i64 n) {
  constexpr i64 kBlock = 512;
  for (i64 i = 0; i < n; i += kBlock) {
    const i64 end = i + kBlock < n ? i + kBlock : n;
    int found = 0;
    for (i64 j = i; j < end; ++j) found |= x[j] != x[j];
    if (found) return true;
  }
  return false;
}

template <class T>
bool is_odd(const T* x, i64 n) {
  using Bits = std::conditional_t<sizeof(T) == 8, i64, i32>;
  constexpr Bits kLeast = sizeof(T) == 8 ? static_cast<Bits>(std::uint64_t{1} << 63) : static_cast<Bits>(std::uint32_t{1} << 31);
  constexpr Bits kInfinity = sizeof(T) == 8 ? static_cast<Bits>(0x7FF0000000000000) : static_cast<Bits>(0x7F800000);
  Bits found = 0;
  for (i64 j = 0; j < n; ++j) {
    Bits b;
    TURBO_COPY(&b, x + j, sizeof b);
    found |= static_cast<Bits>(b == kLeast) | static_cast<Bits>((b & ~kLeast) > kInfinity);
  }
  return found != 0;
}

template <class T>
void ranked(const T* const* p, i64 count, const Compare* steps, i64 many, int from, T* out) {
  using P = Pack<T>;
  alignas(64) T held[kMostRanked][kStrip];
  const T* at[kMostRanked];
  for (i64 k = 0; k < count; ++k) at[k] = p[k];
  for (const Compare* s = steps; s < steps + many; ++s) {
    const T *a = at[s->a], *b = at[s->b];
    T *low = held[s->a], *high = held[s->b];
    if (s->keep != Step::high) at[s->a] = low;
    if (s->keep != Step::low) at[s->b] = high;
    for (i64 j = 0; j < kStrip; j += P::kItems) {
      const P x = P::load(a + j), y = P::load(b + j);
      if (s->keep != Step::high) least(x, y).store(low + j);
      if (s->keep != Step::low) most(x, y).store(high + j);
    }
  }
  TURBO_COPY(out, at[from], sizeof(T) * kStrip);
}

template <class T>
void moved(double* sum, const T* add, const T* drop, double size, i64 n, T* out) {
  const Real by = Real::all(size);
  i64 j = 0;
  for (; j + 8 <= n; j += 8) {
    const Real s = Real::load(sum + j) + (load8(add + j) - load8(drop + j));
    s.store(sum + j);
    store8(s / by, out + j);
  }
  for (; j < n; ++j) {
    sum[j] += static_cast<double>(add[j]) - static_cast<double>(drop[j]);
    out[j] = static_cast<T>(sum[j] / size);
  }
}

#if defined(__GNUC__)
using Four = Half<double>::type;

TURBO_INLINE Four load4(const double* p) {
  Four x;
  TURBO_COPY(&x, p, 32);
  return x;
}
TURBO_INLINE Four load4(const float* p) {
  typedef float Narrow __attribute__((vector_size(16)));
  Narrow x;
  TURBO_COPY(&x, p, 16);
  return __builtin_convertvector(x, Four);
}
TURBO_INLINE void store4(const Four& x, double* p) { TURBO_COPY(p, &x, 32); }
TURBO_INLINE void store4(const Four& x, float* p) {
  typedef float Narrow __attribute__((vector_size(16)));
  const Narrow y = __builtin_convertvector(x, Narrow);
  TURBO_COPY(p, &y, 16);
}
TURBO_INLINE void turn(Four& a, Four& b, Four& c, Four& d) {
  const Four ab = __builtin_shufflevector(a, b, 0, 4, 2, 6), ba = __builtin_shufflevector(a, b, 1, 5, 3, 7);
  const Four cd = __builtin_shufflevector(c, d, 0, 4, 2, 6), dc = __builtin_shufflevector(c, d, 1, 5, 3, 7);
  a = __builtin_shufflevector(ab, cd, 0, 1, 4, 5);
  b = __builtin_shufflevector(ba, dc, 0, 1, 4, 5);
  c = __builtin_shufflevector(ab, cd, 2, 3, 6, 7);
  d = __builtin_shufflevector(ba, dc, 2, 3, 6, 7);
}
#endif

template <class T>
void gather(const T* const* x, i64 n, double* lines) {
  i64 i = 0;
#if defined(__GNUC__)
  for (; i + 4 <= n; i += 4)
    for (int l = 0; l < kLanes; l += 4) {
      Four a = load4(x[l] + i), b = load4(x[l + 1] + i), c = load4(x[l + 2] + i), d = load4(x[l + 3] + i);
      turn(a, b, c, d);
      double* to = lines + i * kLanes + l;
      store4(a, to), store4(b, to + kLanes), store4(c, to + 2 * kLanes), store4(d, to + 3 * kLanes);
    }
#endif
  for (; i < n; ++i)
    for (int l = 0; l < kLanes; ++l) lines[i * kLanes + l] = static_cast<double>(x[l][i]);
}

template <class T>
void scatter(const double* lines, i64 n, T* const* x) {
  i64 i = 0;
#if defined(__GNUC__)
  for (; i + 4 <= n; i += 4)
    for (int l = 0; l < kLanes; l += 4) {
      const double* from = lines + i * kLanes + l;
      Four a = load4(from), b = load4(from + kLanes), c = load4(from + 2 * kLanes), d = load4(from + 3 * kLanes);
      turn(a, b, c, d);
      store4(a, x[l] + i), store4(b, x[l + 1] + i), store4(c, x[l + 2] + i), store4(d, x[l + 3] + i);
    }
#endif
  for (; i < n; ++i)
    for (int l = 0; l < kLanes; ++l) x[l][i] = static_cast<T>(lines[i * kLanes + l]);
}

void running(double* lines, i64 size, i64 n) {
  const Real by = Real::all(static_cast<double>(size));
  Real sum = Real::all(0.0), drop = Real::load(lines);
  for (i64 i = 0; i < size; ++i) sum = sum + Real::load(lines + i * kLanes);
  (sum / by).store(lines);
  for (i64 i = 1; i < n; ++i) {
    const Real x = Real::load(lines + i * kLanes);
    sum = sum + (Real::load(lines + (i + size - 1) * kLanes) - drop);
    (sum / by).store(lines + i * kLanes);
    drop = x;
  }
}

template <class T>
double running_line(double sum, const T* add, const T* drop, double size, i64 n, T* out) {
  // Differences and quotients in vectors: only the sum itself goes one by one.
  constexpr i64 kBlock = 256;
  alignas(64) double held[kBlock];
  const Real by = Real::all(size);
  for (i64 i = 0; i < n; i += kBlock) {
    const i64 count = n - i < kBlock ? n - i : kBlock, whole = count / 8 * 8;
    for (i64 j = 0; j < whole; j += 8) (load8(add + i + j) - load8(drop + i + j)).store(held + j);
    for (i64 j = whole; j < count; ++j) held[j] = static_cast<double>(add[i + j]) - static_cast<double>(drop[i + j]);
    for (i64 j = 0; j < count; ++j) held[j] = sum += held[j];
    for (i64 j = 0; j < whole; j += 8) store8(Real::load(held + j) / by, out + i + j);
    for (i64 j = whole; j < count; ++j) out[i + j] = static_cast<T>(held[j] / size);
  }
  return sum;
}

void spline(double* c, i64 n, const double* poles, const double* powers, int count, double gain, Edge edge) {
  const auto at = [c](i64 i) TURBO_LAMBDA { return Real::load(c + i * kLanes); };
  const auto put = [c](const Real& x, i64 i) TURBO_LAMBDA { x.store(c + i * kLanes); };
  const auto all = [](double x) TURBO_LAMBDA { return Real::all(x); };
  for (i64 i = 0; i < n; ++i) put(at(i) * all(gain), i);
  for (int p = 0; p < count; ++p) {
    const double z = poles[p], power = powers[p];
    double zi = z;
    Real first = at(0);
    if (edge == Edge::mirror) {
      first = first + all(power) * at(n - 1);
      for (i64 i = 1; i < n - 1; ++i, zi *= z) first = first + all(zi) * (at(i) + all(power) * at(n - 1 - i));
      first = first / all(1 - power * power);
    } else if (edge == Edge::wrap) {
      for (i64 i = 1; i < n; ++i, zi *= z) first = first + all(zi) * at(n - i);
      first = first / all(1 - zi);
    } else {
      Real sum = first + all(power) * at(n - 1);
      for (i64 i = 1; i < n; ++i, zi *= z) sum = sum + all(zi) * (at(i) + all(power) * at(n - 1 - i));
      first = first + sum * all(z) / all(1 - power * power);
    }
    put(first, 0);
    const Real pole = all(z);
    Real last = first;
    for (i64 i = 1; i < n; ++i) {
      last = at(i) + pole * last;
      put(last, i);
    }
    if (edge == Edge::mirror) {
      last = (pole * at(n - 2) + last) * pole / all(z * z - 1);
    } else if (edge == Edge::wrap) {
      zi = z;
      for (i64 i = 0; i < n - 1; ++i, zi *= z) last = last + all(zi) * at(i);
      last = last * all(z / (zi - 1));
    } else {
      last = last * all(z / (z - 1));
    }
    put(last, n - 1);
    for (i64 i = n - 2; i >= 0; --i) {
      last = pole * (last - at(i));
      put(last, i);
    }
  }
}

// ---- Lines -----------------------------------------------------------------

constexpr i64 kMostTerms = 16;  // of a recursion

// f(what line i has) for all i, in place.
template <class F>
TURBO_INLINE void along(double* lines, i64 n, bool back, F&& f) {
  const i64 step = back ? -kLanes : kLanes;
  double* at = back ? lines + (n - 1) * kLanes : lines;
  for (i64 i = 0; i < n; ++i, at += step) f(Real::load(at)).store(at);
}

// kParts of the sections in one pass: each has its own chain of results to
// wait for, so they overlap.
template <int kParts>
TURBO_INLINE void sections_of(const double* sos, double* lines, i64 n, bool back, double* state) {
  Real z0[kParts], z1[kParts], b0[kParts], b1[kParts], b2[kParts], a1[kParts], a2[kParts];
  for (int s = 0; s < kParts; ++s) {
    const double* c = sos + 6 * s;
    z0[s] = Real::load(state + 2 * s * kLanes);
    z1[s] = Real::load(state + (2 * s + 1) * kLanes);
    b0[s] = Real::all(c[0]), b1[s] = Real::all(c[1]), b2[s] = Real::all(c[2]), a1[s] = Real::all(c[4]), a2[s] = Real::all(c[5]);
  }
  along(lines, n, back, [&](Real x) TURBO_LAMBDA {
    for (int s = 0; s < kParts; ++s) {
      const Real y = b0[s] * x + z0[s];
      z0[s] = b1[s] * x - a1[s] * y + z1[s];
      z1[s] = b2[s] * x - a2[s] * y;
      x = y;
    }
    return x;
  });
  for (int s = 0; s < kParts; ++s) {
    z0[s].store(state + 2 * s * kLanes);
    z1[s].store(state + (2 * s + 1) * kLanes);
  }
}

void sections(const double* sos, i64 count, double* lines, i64 n, bool back, double* state) {
  for (; count >= 2; count -= 2, sos += 12, state += 4 * kLanes) sections_of<2>(sos, lines, n, back, state);
  if (count) sections_of<1>(sos, lines, n, back, state);
}

void recursive(const double* b, const double* a, i64 terms, double* lines, i64 n, bool back, double* state) {
  Real z[kMostTerms], up[kMostTerms], down[kMostTerms];
  const i64 last = terms - 1;
  for (i64 k = 0; k < terms; ++k) up[k] = Real::all(b[k]), down[k] = Real::all(a[k]);
  for (i64 k = 0; k < last; ++k) z[k] = Real::load(state + k * kLanes);
  along(lines, n, back, [&](const Real& x) TURBO_LAMBDA {
    const Real y = z[0] + up[0] * x;
    for (i64 k = 1; k < last; ++k) z[k - 1] = z[k] + x * up[k] - y * down[k];
    z[last - 1] = x * up[last] - y * down[last];
    return y;
  });
  for (i64 k = 0; k < last; ++k) z[k].store(state + k * kLanes);
}

// A number through one section.
TURBO_INLINE double through(const double* c, double* z, double x) {
  const double y = c[0] * x + z[0];
  z[0] = c[1] * x - c[4] * y + z[1];
  z[1] = c[2] * x - c[5] * y;
  return y;
}

void sections_plain(const double* sos, i64 count, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) {
  for (i64 i = 0; i < n; ++i) {
    double v = x[i * xs];
    for (i64 s = 0; s < count; ++s) v = through(sos + 6 * s, state + 2 * s, v);
    y[i * ys] = v;
  }
}

void section_alone(const double* c, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) {
  double z[2] = {state[0], state[1]};
  for (i64 i = 0; i < n; ++i) y[i * ys] = through(c, z, x[i * xs]);
  state[0] = z[0], state[1] = z[1];
}

#if defined(__GNUC__)
typedef double Two __attribute__((vector_size(16)));

// Every section is one number behind the one before it, so that none waits for
// another and two of them fit into a register. Then a number takes as long as
// the four operations of one section that wait for each other.
template <int kPairs, int kOne>
void sections_staggered(const double* sos, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) {
  constexpr int kCount = 2 * kPairs + kOne, kLate = kCount - 1;
  if (n < 2 * kCount) return sections_plain(sos, kCount, x, xs, y, ys, n, state);
  // The first numbers, up to where each section has to be.
  double made[kCount], line[kCount];  // what each section made last
  for (int i = 0; i < kLate; ++i) line[i] = x[i * xs];
  for (int s = 0; s < kCount; ++s) {
    for (int i = 0; i < kLate - s; ++i) line[i] = through(sos + 6 * s, state + 2 * s, line[i]);
    made[s] = s < kLate ? line[kLate - s - 1] : 0.0;
  }
  Two z0[kPairs], z1[kPairs], b0[kPairs], b1[kPairs], b2[kPairs], a1[kPairs], a2[kPairs], v[kPairs];
  for (int p = 0; p < kPairs; ++p) {
    const double *c = sos + 12 * p, *d = c + 6, *z = state + 4 * p;
    z0[p] = Two{z[0], z[2]}, z1[p] = Two{z[1], z[3]}, v[p] = Two{made[2 * p], made[2 * p + 1]};
    b0[p] = Two{c[0], d[0]}, b1[p] = Two{c[1], d[1]}, b2[p] = Two{c[2], d[2]}, a1[p] = Two{c[4], d[4]}, a2[p] = Two{c[5], d[5]};
  }
  double one[2] = {state[2 * kCount - 2], state[2 * kCount - 1]}, last = 0.0;
  const double* of_one = sos + 6 * (kCount - 1);
  for (i64 i = kLate; i < n; ++i) {
    Two in[kPairs];
    in[0] = __builtin_shufflevector(Two{x[i * xs], 0.0}, v[0], 0, 2);
    for (int p = 1; p < kPairs; ++p) in[p] = __builtin_shufflevector(v[p - 1], v[p], 1, 2);
    if constexpr (kOne) last = through(of_one, one, v[kPairs - 1][1]);
    for (int p = 0; p < kPairs; ++p) {
      v[p] = b0[p] * in[p] + z0[p];
      z0[p] = b1[p] * in[p] - a1[p] * v[p] + z1[p];
      z1[p] = b2[p] * in[p] - a2[p] * v[p];
    }
    if constexpr (kOne) y[(i - kLate) * ys] = last;
    else y[(i - kLate) * ys] = v[kPairs - 1][1];
  }
  for (int p = 0; p < kPairs; ++p) {
    double* z = state + 4 * p;
    z[0] = z0[p][0], z[2] = z0[p][1], z[1] = z1[p][0], z[3] = z1[p][1];
    made[2 * p] = v[p][0], made[2 * p + 1] = v[p][1];
  }
  if constexpr (kOne) state[2 * kCount - 2] = one[0], state[2 * kCount - 1] = one[1];
  // Section s still has its last s numbers to do.
  for (int s = 1; s < kCount; ++s) {
    double next = made[s - 1];
    for (int i = 0; i < s; ++i) {
      const double in = next;
      if (i < s - 1) next = line[i];
      line[i] = through(sos + 6 * s, state + 2 * s, in);
    }
  }
  for (int i = 0; i < kLate; ++i) y[(n - kLate + i) * ys] = line[i];
}

// kStates of one recursion, two in a register.
template <int kStates>
void recursion_of(const double* b, const double* a, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) {
  constexpr int kPairs = (kStates + 1) / 2;
  constexpr bool kOdd = kStates % 2;
  const Two none = {-0.0, -0.0};  // changes nothing in a sum
  Two z[kPairs], up[kPairs], down[kPairs];
  for (int p = 0; p < kPairs; ++p) {
    const int i = 2 * p;
    const bool both = i + 1 < kStates;
    z[p] = Two{state[i], both ? state[i + 1] : 0.0}, up[p] = Two{b[i + 1], both ? b[i + 2] : 0.0}, down[p] = Two{a[i + 1], both ? a[i + 2] : 0.0};
  }
  for (i64 i = 0; i < n; ++i) {
    const double in = x[i * xs], made = z[0][0] + b[0] * in;
    const Two ins = {in, in}, outs = {made, made};
    for (int p = 0; p + 1 < kPairs; ++p) z[p] = __builtin_shufflevector(z[p], z[p + 1], 1, 2) + ins * up[p] - outs * down[p];
    const Two rest = kOdd ? none : __builtin_shufflevector(z[kPairs - 1], none, 1, 2);
    z[kPairs - 1] = rest + ins * up[kPairs - 1] - outs * down[kPairs - 1];
    y[i * ys] = made;
  }
  for (int k = 0; k < kStates; ++k) state[k] = z[k / 2][k % 2];
}
#else
template <int kPairs, int kOne>
void sections_staggered(const double* sos, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) {
  sections_plain(sos, 2 * kPairs + kOne, x, xs, y, ys, n, state);
}

template <int kStates>
void recursion_of(const double* b, const double* a, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) {
  double z[kStates + 1];
  for (int k = 0; k < kStates; ++k) z[k] = state[k];
  z[kStates] = -0.0;
  for (i64 i = 0; i < n; ++i) {
    const double in = x[i * xs], made = z[0] + b[0] * in;
    for (int k = 0; k < kStates; ++k) z[k] = z[k + 1] + in * b[k + 1] - made * a[k + 1];
    y[i * ys] = made;
  }
  for (int k = 0; k < kStates; ++k) state[k] = z[k];
}
#endif

void section_line(const double* sos, i64 count, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) {
  switch (count) {
    case 1: return section_alone(sos, x, xs, y, ys, n, state);
    case 2: return sections_staggered<1, 0>(sos, x, xs, y, ys, n, state);
    case 3: return sections_staggered<1, 1>(sos, x, xs, y, ys, n, state);
    case 4: return sections_staggered<2, 0>(sos, x, xs, y, ys, n, state);
    case 5: return sections_staggered<2, 1>(sos, x, xs, y, ys, n, state);
    case 6: return sections_staggered<3, 0>(sos, x, xs, y, ys, n, state);
    case 7: return sections_staggered<3, 1>(sos, x, xs, y, ys, n, state);
    case 8: return sections_staggered<4, 0>(sos, x, xs, y, ys, n, state);
    default: break;
  }
  constexpr i64 kBlock = 512;
  double held[kBlock];
  for (i64 i = 0; i < n; i += kBlock) {
    const i64 items = n - i < kBlock ? n - i : kBlock;
    section_line(sos, 8, x + i * xs, xs, held, 1, items, state);
    section_line(sos + 48, count - 8, held, 1, y + i * ys, ys, items, state + 16);
  }
}

template <int... kStates>
TURBO_INLINE void recursion_with(i64 states, std::integer_sequence<int, kStates...>, const double* b, const double* a, const double* x, i64 xs,
                                 double* y, i64 ys, i64 n, double* state) {
  (void)((states == kStates + 1 && (recursion_of<kStates + 1>(b, a, x, xs, y, ys, n, state), true)) || ...);
}

void recursive_line(const double* b, const double* a, i64 terms, const double* x, i64 xs, double* y, i64 ys, i64 n, double* state) {
  recursion_with(terms - 1, std::make_integer_sequence<int, kMostTerms - 1>(), b, a, x, xs, y, ys, n, state);
}

void resampled_line(const double* line, const double* h, i64 taps, const i64* at, const i64* from, i64 n, double* out) {
  const auto some = [&](i64 k, auto count) TURBO_LAMBDA {
    constexpr int kMany = decltype(count)::value;
    double sum[kMany] = {};
    for (i64 t = 0; t < taps; ++t)
      for (int i = 0; i < kMany; ++i) sum[i] += line[at[k + i] + t] * h[from[k + i] + t];
    for (int i = 0; i < kMany; ++i) out[k + i] = sum[i];
  };
  i64 k = 0;
  for (; k + 6 <= n; k += 6) some(k, std::integral_constant<int, 6>());
  for (; k < n; ++k) some(k, std::integral_constant<int, 1>());
}

void resampled(const double* lines, const double* h, i64 taps, const i64* at, const i64* from, i64 n, double* out) {
  // Four results at a time, so that a sum does not wait for its last step.
  const auto some = [&](i64 k, auto count) TURBO_LAMBDA {
    constexpr int kMany = decltype(count)::value;
    Real sum[kMany];
    for (int i = 0; i < kMany; ++i) sum[i] = Real::all(0.0);
    for (i64 t = 0; t < taps; ++t)
      for (int i = 0; i < kMany; ++i) sum[i] = sum[i] + Real::load(lines + (at[k + i] + t) * kLanes) * Real::all(h[from[k + i] + t]);
    for (int i = 0; i < kMany; ++i) sum[i].store(out + (k + i) * kLanes);
  };
  i64 k = 0;
  for (; k + 4 <= n; k += 4) some(k, std::integral_constant<int, 4>());
  for (; k < n; ++k) some(k, std::integral_constant<int, 1>());
}

void exponents(const double* x, const double* places, i64 d, i64 step, i64 n, double* out) {
  packs<8>(
      n,
      [&](i64 j) TURBO_LAMBDA {
        Real sum = Real::all(0.0);
        for (i64 k = 0; k < d; ++k) {
          const Real r = Real::all(x[k]) - Real::load(places + k * step + j);
          sum = sum + r * r;
        }
        ((Real::all(-1.0) * sum) / Real::all(2.0)).store(out + j);
      },
      [&](i64 j) TURBO_LAMBDA {
        double sum = 0.0;
        for (i64 k = 0; k < d; ++k) sum += (x[k] - places[k * step + j]) * (x[k] - places[k * step + j]);
        out[j] = -sum / 2.0;
      });
}

void add_part(const double* part, double value, double norm, i64 n, double* sum) {
  const Real v = Real::all(value), scale = Real::all(norm);
  i64 j = 0;
  for (; j + 8 <= n; j += 8) (Real::load(sum + j) + v * (Real::load(part + j) * scale)).store(sum + j);
  for (; j < n; ++j) sum[j] += value * (part[j] * norm);
}

void against(const double* v, const double* rows, i64 n, double* sum) {
  Real s = Real::load(sum);
  for (i64 i = 0; i < n; ++i) s = s + Real::all(v[i]) * Real::load(rows + 8 * i);
  s.store(sum);
}

void without(const double* v, const double* by, double* rows, i64 n, i64 next, double* line, double* squares) {
  const Real all = Real::load(by);
  double s = *squares;
  for (i64 i = 0; i < n; ++i) {
    (Real::load(rows + 8 * i) - all * Real::all(v[i])).store(rows + 8 * i);
    const double x = rows[8 * i + next];
    line[i] = x;
    s += x * x;
  }
  *squares = s;
}

void squares(const double* rows, i64 n, double* sum) {
  Real s = Real::all(0.0);
  for (i64 i = 0; i < n; ++i) {
    const Real x = Real::load(rows + 8 * i);
    s = s + x * x;
  }
  s.store(sum);
}

// ---- Interpolation ---------------------------------------------------------

#if defined(__GNUC__)
typedef i64 Mask4 __attribute__((vector_size(32)));
typedef i32 Int4 __attribute__((vector_size(16)));

TURBO_INLINE bool holds(const Mask4& m) {
  typedef i64 Two __attribute__((vector_size(16)));
  Two low, high;
  TURBO_COPY(&low, &m, 16);
  TURBO_COPY(&high, reinterpret_cast<const char*>(&m) + 16, 16);
  low &= high;
  return (low[0] & low[1]) != 0;
}

// The weights of the taps for points x past the second or only tap before them.
template <int kOrder>
TURBO_INLINE void weigh(const Four& x, Four* w) {
  const Four one = Four{} + 1.0;
  if constexpr (kOrder == 1) {
    w[0] = 1.0 - x;
    w[1] = one - w[0];
  } else {
    const Four z = 1.0 - x;
    w[1] = (x * x * (x - 2.0) * 3.0 + 4.0) / 6.0;
    w[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
    w[0] = z * z * z / 6.0;
    w[3] = one - w[0] - w[1] - w[2];
  }
}

// The taps next to each other on the last axis for four points, by tap.
template <int kOrder, class T>
TURBO_INLINE void read_taps(const T* const* q, Four* tap) {
  if constexpr (kOrder == 1) {
    const Four a{static_cast<double>(q[0][0]), static_cast<double>(q[0][1]), static_cast<double>(q[2][0]), static_cast<double>(q[2][1])};
    const Four b{static_cast<double>(q[1][0]), static_cast<double>(q[1][1]), static_cast<double>(q[3][0]), static_cast<double>(q[3][1])};
    tap[0] = __builtin_shufflevector(a, b, 0, 4, 2, 6);
    tap[1] = __builtin_shufflevector(a, b, 1, 5, 3, 7);
  } else {
    for (int l = 0; l < 4; ++l) tap[l] = load4(q[l]);
    turn(tap[0], tap[1], tap[2], tap[3]);
  }
}

template <int kAxes, int kOrder, class T>
i64 affine_as(const T* image, const i64* shape, const i64* step, const Places& places, i64 lo, i64 n, T* out) {
  constexpr int kTaps = kOrder + 1, kBefore = kOrder / 2;
  for (; lo + 4 <= n; lo += 4) {
    Four w[kAxes][kTaps];
    alignas(16) i32 first[kAxes][4];
    Mask4 inside{-1, -1, -1, -1};
    const double at = static_cast<double>(lo);
    const Four column{at, at + 1, at + 2, at + 3};
    for (int a = 0; a < kAxes; ++a) {
      const Four place = (places.at[a] ? load4(places.at[a] + lo) : places.start[a] + column * places.step[a]) + places.pad;
      inside &= (place >= static_cast<double>(kBefore)) & (place < static_cast<double>(shape[a] - kOrder + kBefore));
      const Int4 whole = __builtin_convertvector(place, Int4);
      TURBO_COPY(first[a], &whole, 16);
      weigh<kOrder>(place - __builtin_convertvector(whole, Four), w[a]);
    }
    if (!holds(inside)) return lo;
    const T* base[4];
    for (int l = 0; l < 4; ++l) {
      i64 from = 0;
      for (int a = 0; a < kAxes; ++a) from += (first[a][l] - kBefore) * step[a];
      base[l] = image + from;
    }
    Four sum{};
    const auto row = [&](i64 from, const auto&... weight) TURBO_LAMBDA {
      const T* q[4] = {base[0] + from, base[1] + from, base[2] + from, base[3] + from};
      Four tap[kTaps];
      read_taps<kOrder>(q, tap);
      for (int s = 0; s < kTaps; ++s) sum = sum + (tap[s] * ... * weight) * w[kAxes - 1][s];
    };
    for (int r = 0; r < kTaps; ++r) {
      if constexpr (kAxes == 2) row(r * step[0], w[0][r]);
      else
        for (int m = 0; m < kTaps; ++m) row(r * step[0] + m * step[1], w[0][r], w[1][m]);
    }
    store4(sum, out + lo);
  }
  return lo;
}

template <int kAxes, int kOrder, class T>
i64 zoomed_as(const T* image, i64 length, const i64* row, const double* row_weight, i64 rows, const Taps& taps, i64 lo, i64 n, T* out) {
  constexpr int kTaps = kOrder + 1;
  for (; lo + 4 <= n; lo += 4) {
    const i64* first = taps.first + lo;
    bool inside = true;
    for (int l = 0; l < 4; ++l) inside &= first[l] >= 0 && first[l] + kOrder < length;
    if (!inside) return lo;
    Four sum{};
    for (i64 r = 0; r < rows; ++r) {
      const T* from = image + row[r];
      const T* q[4] = {from + first[0], from + first[1], from + first[2], from + first[3]};
      Four tap[kTaps];
      read_taps<kOrder>(q, tap);
      for (int s = 0; s < kTaps; ++s) {
        Four x = tap[s];
        for (int a = 0; a < kAxes - 1; ++a) x = x * row_weight[r * (kAxes - 1) + a];
        sum = sum + x * load4(taps.weight + s * taps.count + lo);
      }
    }
    store4(sum, out + lo);
  }
  return lo;
}

template <class T>
i64 affine(const T* image, const i64* shape, const i64* step, int axes, int order, const Places& places, i64 lo, i64 n, T* out) {
  if (axes == 2) return order == 1 ? affine_as<2, 1>(image, shape, step, places, lo, n, out) : affine_as<2, 3>(image, shape, step, places, lo, n, out);
  return order == 1 ? affine_as<3, 1>(image, shape, step, places, lo, n, out) : affine_as<3, 3>(image, shape, step, places, lo, n, out);
}
template <class T>
i64 zoomed(const T* image, i64 length, int axes, int order, const i64* row, const double* row_weight, i64 rows, const Taps& taps, i64 lo,
           i64 n, T* out) {
  if (axes == 2) return order == 1 ? zoomed_as<2, 1>(image, length, row, row_weight, rows, taps, lo, n, out)
                                   : zoomed_as<2, 3>(image, length, row, row_weight, rows, taps, lo, n, out);
  return order == 1 ? zoomed_as<3, 1>(image, length, row, row_weight, rows, taps, lo, n, out)
                    : zoomed_as<3, 3>(image, length, row, row_weight, rows, taps, lo, n, out);
}
#else
template <class T>
i64 affine(const T*, const i64*, const i64*, int, int, const Places&, i64 lo, i64, T*) { return lo; }
template <class T>
i64 zoomed(const T*, i64, int, int, const i64*, const double*, i64, const Taps&, i64 lo, i64, T*) { return lo; }
#endif

// ---- Bytes -----------------------------------------------------------------

template <bool kAny>
TURBO_INLINE bool bytes_as(const u8* const* p, i64 count, const u8* is, const u8* mask, i64 n, u8* out) {
  constexpr i64 kBlock = 64;
  u8 differs = 0;
  for (i64 j = 0; j < n; j += kBlock) {
    const i64 items = n - j < kBlock ? n - j : kBlock;
    u8 found[kBlock];
    if (items == kBlock) {
      TURBO_COPY(found, p[0] + j, kBlock);
      for (i64 k = 1; k < count; ++k)
        for (i64 l = 0; l < kBlock; ++l) found[l] = static_cast<u8>(kAny ? found[l] | p[k][j + l] : found[l] & p[k][j + l]);
    } else {
      for (i64 l = 0; l < items; ++l) {
        u8 x = p[0][j + l];
        for (i64 k = 1; k < count; ++k) x = static_cast<u8>(kAny ? x | p[k][j + l] : x & p[k][j + l]);
        found[l] = x;
      }
    }
    if (mask)
      for (i64 l = 0; l < items; ++l) found[l] = mask[j + l] ? found[l] : is[j + l];
    for (i64 l = 0; l < items; ++l) differs |= static_cast<u8>(found[l] ^ is[j + l]);
    TURBO_COPY(out + j, found, static_cast<std::size_t>(items));
  }
  return differs != 0;
}

bool bytes(const u8* const* p, i64 count, bool any, const u8* is, const u8* mask, i64 n, u8* out) {
  return any ? bytes_as<true>(p, count, is, mask, n, out) : bytes_as<false>(p, count, is, mask, n, out);
}

void stream(void* to, const void* from, i64 bytes) {
#if defined(__SSE2__) || defined(_M_X64)
  auto* t = static_cast<__m128i*>(to);
  auto* f = static_cast<const __m128i*>(from);
  for (; bytes >= 64; bytes -= 64, t += 4, f += 4)
    for (int k = 0; k < 4; ++k) _mm_stream_si128(t + k, _mm_loadu_si128(f + k));
  TURBO_COPY(t, f, static_cast<std::size_t>(bytes));
  _mm_sfence();  // before others may read it
#else
  TURBO_COPY(to, from, static_cast<std::size_t>(bytes));
#endif
}

template <class T>
constexpr ImageLoops<T> table() {
  return {correlate1d<T>, weighted<T>, extreme<T>, window<T>, doubled<T>, has_nan<T>, is_odd<T>, ranked<T>,
          moved<T>, gather<T>, scatter<T>, running, running_line<T>, affine<T>, zoomed<T>};
}

}  // namespace

extern const Loops TURBOSCI_LOOPS;
const Loops TURBOSCI_LOOPS = {table<double>(), table<float>(), bytes, spline, sections, recursive, section_line, recursive_line, resampled, resampled_line, exponents, add_part, against, without, squares, stream, kFourier, TURBOSCI_NAME};

}  // namespace turbosci

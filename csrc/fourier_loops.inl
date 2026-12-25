// Fourier transforms of a few lines side by side, for image_loops.inl. Radices,
// their order and every sum are those of scipy's C++ code for transforms (ducc
// by M. Reinecke, see NOTICE), so the bits are the same.
namespace turbosci {
namespace {

#if defined(__GNUC__)
#if defined(__AVX2__)
typedef double Way __attribute__((vector_size(32)));
#else
typedef double Way __attribute__((vector_size(16)));
#endif
constexpr i64 kWays = sizeof(Way) / sizeof(double);
#else
constexpr i64 kWays = 2;
struct Way {
  double v[2];
  double& operator[](i64 k) { return v[k]; }
  double operator[](i64 k) const { return v[k]; }
};
TURBO_INLINE Way operator+(const Way& a, const Way& b) { return {a.v[0] + b.v[0], a.v[1] + b.v[1]}; }
TURBO_INLINE Way operator-(const Way& a, const Way& b) { return {a.v[0] - b.v[0], a.v[1] - b.v[1]}; }
TURBO_INLINE Way operator*(const Way& a, const Way& b) { return {a.v[0] * b.v[0], a.v[1] * b.v[1]}; }
TURBO_INLINE Way operator*(const Way& a, double b) { return {a.v[0] * b, a.v[1] * b}; }
TURBO_INLINE Way operator*(double b, const Way& a) { return {b * a.v[0], b * a.v[1]}; }
TURBO_INLINE Way operator-(const Way& a) { return {-a.v[0], -a.v[1]}; }
#endif

struct Pair {
  Way r, i;
};
TURBO_INLINE Pair operator+(const Pair& a, const Pair& b) { return {a.r + b.r, a.i + b.i}; }
TURBO_INLINE Pair operator-(const Pair& a, const Pair& b) { return {a.r - b.r, a.i - b.i}; }

// a times -i forward, times i back.
template <bool kAhead>
TURBO_INLINE Pair turned(const Pair& a) {
  if constexpr (kAhead) return {a.i, -a.r};
  else return {-a.i, a.r};
}

// a times the conjugate of a root forward, times the root back.
template <bool kAhead>
TURBO_INLINE Pair times(const Pair& a, const Way& r, const Way& i) {
  if constexpr (kAhead) return {a.r * r + a.i * i, a.i * r - a.r * i};
  else return {a.r * r - a.i * i, a.r * i + a.i * r};
}
template <bool kAhead>
TURBO_INLINE Pair times(const Pair& a, const double* w) {
  if constexpr (kAhead) return {a.r * w[0] + a.i * w[1], a.i * w[0] - a.r * w[1]};
  else return {a.r * w[0] - a.i * w[1], a.r * w[1] + a.i * w[0]};
}

// y[k] and y[R - k] from the sums s[j] = x[j] + x[R - j] and differences.
template <int kTerms>
TURBO_INLINE void odd_pair(const Pair& first, const Pair* s, const Pair* d, const double* c, const double* t, Pair& low, Pair& high) {
  Pair a = first;
  for (int j = 0; j < kTerms; ++j) a.r = a.r + c[j] * s[j].r, a.i = a.i + c[j] * s[j].i;
  Way br = t[0] * d[0].i, bi = t[0] * d[0].r;
  for (int j = 1; j < kTerms; ++j) br = br + t[j] * d[j].i, bi = bi + t[j] * d[j].r;
  const Pair b{-br, bi};
  low = a + b;
  high = a - b;
}

template <int kRadix, bool kAhead>
TURBO_INLINE void wing(const Pair* x, Pair* y) {
  constexpr double kSide = kAhead ? -1 : 1;
  if constexpr (kRadix == 2) {
    y[0] = x[0] + x[1];
    y[1] = x[0] - x[1];
  } else if constexpr (kRadix == 3) {
    constexpr double tr = -0.5, ti = kSide * 0.8660254037844386467637231707529362;
    const Pair s = x[1] + x[2], d = x[1] - x[2];
    y[0] = x[0] + s;
    const Pair a{x[0].r + s.r * tr, x[0].i + s.i * tr}, b{-(d.i * ti), d.r * ti};
    y[1] = a + b;
    y[2] = a - b;
  } else if constexpr (kRadix == 4) {
    const Pair t2 = x[0] + x[2], t1 = x[0] - x[2], t3 = x[1] + x[3], t4 = turned<kAhead>(x[1] - x[3]);
    y[0] = t2 + t3;
    y[2] = t2 - t3;
    y[1] = t1 + t4;
    y[3] = t1 - t4;
  } else if constexpr (kRadix == 5) {
    constexpr double c1 = 0.3090169943749474241022934171828191, c2 = -0.8090169943749474241022934171828191;
    constexpr double t1 = kSide * 0.9510565162951535721164393333793821, t2 = kSide * 0.5877852522924731291687059546390728;
    const Pair s[2] = {x[1] + x[4], x[2] + x[3]}, d[2] = {x[1] - x[4], x[2] - x[3]};
    y[0] = x[0] + s[0] + s[1];
    constexpr double c[2][2] = {{c1, c2}, {c2, c1}}, t[2][2] = {{t1, t2}, {t2, -t1}};
    odd_pair<2>(x[0], s, d, c[0], t[0], y[1], y[4]);
    odd_pair<2>(x[0], s, d, c[1], t[1], y[2], y[3]);
  } else if constexpr (kRadix == 7) {
    constexpr double c1 = 0.6234898018587335305250048840042398, c2 = -0.2225209339563144042889025644967948, c3 = -0.9009688679024191262361023195074451;
    constexpr double t1 = kSide * 0.7818314824680298087084445266740578, t2 = kSide * 0.9749279121818236070181316829939312, t3 = kSide * 0.433883739117558120475768332848359;
    const Pair s[3] = {x[1] + x[6], x[2] + x[5], x[3] + x[4]}, d[3] = {x[1] - x[6], x[2] - x[5], x[3] - x[4]};
    y[0] = x[0] + s[0] + s[1] + s[2];
    constexpr double c[3][3] = {{c1, c2, c3}, {c2, c3, c1}, {c3, c1, c2}}, t[3][3] = {{t1, t2, t3}, {t2, -t3, -t1}, {t3, -t1, t2}};
    odd_pair<3>(x[0], s, d, c[0], t[0], y[1], y[6]);
    odd_pair<3>(x[0], s, d, c[1], t[1], y[2], y[5]);
    odd_pair<3>(x[0], s, d, c[2], t[2], y[3], y[4]);
  } else if constexpr (kRadix == 8) {
    constexpr double h = 0.707106781186547524400844362104849;
    Pair a1 = x[1] + x[5], a5 = x[1] - x[5], a3 = x[3] + x[7], a7 = turned<kAhead>(x[3] - x[7]);
    const Pair b1 = a1 + a3, b3 = turned<kAhead>(a1 - a3);
    Pair b5 = a5 + a7, b7 = a5 - a7;
    if constexpr (kAhead) {
      b5 = {h * (b5.r + b5.i), h * (b5.i - b5.r)};
      b7 = {h * (b7.i - b7.r), h * (-b7.r - b7.i)};
    } else {
      b5 = {h * (b5.r - b5.i), h * (b5.i + b5.r)};
      b7 = {h * (-b7.r - b7.i), h * (b7.r - b7.i)};
    }
    const Pair a0 = x[0] + x[4], a4 = x[0] - x[4], a2 = x[2] + x[6], a6 = turned<kAhead>(x[2] - x[6]);
    const Pair b0 = a0 + a2, b2 = a0 - a2, b4 = a4 + a6, b6 = a4 - a6;
    y[0] = b0 + b1;
    y[4] = b0 - b1;
    y[2] = b2 + b3;
    y[6] = b2 - b3;
    y[1] = b4 + b5;
    y[5] = b4 - b5;
    y[3] = b6 + b7;
    y[7] = b6 - b7;
  } else {
    static_assert(kRadix == 11);
    constexpr double c1 = 0.8412535328311811688618116489193677, c2 = 0.4154150130018864255292741492296232, c3 = -0.1423148382732851404437926686163697,
                     c4 = -0.6548607339452850640569250724662936, c5 = -0.9594929736144973898903680570663277;
    constexpr double t1 = kSide * 0.5406408174555975821076359543186917, t2 = kSide * 0.9096319953545183714117153830790285,
                     t3 = kSide * 0.9898214418809327323760920377767188, t4 = kSide * 0.7557495743542582837740358439723444,
                     t5 = kSide * 0.2817325568414296977114179153466169;
    const Pair s[5] = {x[1] + x[10], x[2] + x[9], x[3] + x[8], x[4] + x[7], x[5] + x[6]};
    const Pair d[5] = {x[1] - x[10], x[2] - x[9], x[3] - x[8], x[4] - x[7], x[5] - x[6]};
    y[0] = x[0] + s[0] + s[1] + s[2] + s[3] + s[4];
    constexpr double c[5][5] = {{c1, c2, c3, c4, c5}, {c2, c4, c5, c3, c1}, {c3, c5, c2, c1, c4}, {c4, c3, c1, c5, c2}, {c5, c1, c4, c2, c3}};
    constexpr double t[5][5] = {{t1, t2, t3, t4, t5}, {t2, t4, -t5, -t3, -t1}, {t3, -t5, -t2, t1, t4}, {t4, -t3, t1, t5, -t2}, {t5, -t1, t4, -t2, t3}};
    odd_pair<5>(x[0], s, d, c[0], t[0], y[1], y[10]);
    odd_pair<5>(x[0], s, d, c[1], t[1], y[2], y[9]);
    odd_pair<5>(x[0], s, d, c[2], t[2], y[3], y[8]);
    odd_pair<5>(x[0], s, d, c[3], t[3], y[4], y[7]);
    odd_pair<5>(x[0], s, d, c[4], t[4], y[5], y[6]);
  }
}

template <int kRadix, bool kAhead>
void complex_pass(i64 l1, i64 ido, const double* w, const Pair* from, Pair* to) {
  for (i64 k = 0; k < l1; ++k)
    for (i64 i = 0; i < ido; ++i) {
      Pair x[kRadix], y[kRadix];
      for (int j = 0; j < kRadix; ++j) x[j] = from[i + ido * (j + kRadix * k)];
      wing<kRadix, kAhead>(x, y);
      to[i + ido * k] = y[0];
      if (i == 0) {
        for (int j = 1; j < kRadix; ++j) to[ido * (k + l1 * j)] = y[j];
      } else {
        const double* at = w + 2 * (i - 1) * (kRadix - 1);
        for (int j = 1; j < kRadix; ++j) to[i + ido * (k + l1 * j)] = times<kAhead>(y[j], at + 2 * (j - 1));
      }
    }
}

template <bool kAhead>
Pair* complex_passes(const FourierPass* passes, int count, Pair* a, Pair* b) {
  for (int p = 0; p < count; ++p) {
    const FourierPass& at = passes[p];
    switch (at.radix) {
      case 2: complex_pass<2, kAhead>(at.l1, at.ido, at.roots, a, b); break;
      case 3: complex_pass<3, kAhead>(at.l1, at.ido, at.roots, a, b); break;
      case 4: complex_pass<4, kAhead>(at.l1, at.ido, at.roots, a, b); break;
      case 5: complex_pass<5, kAhead>(at.l1, at.ido, at.roots, a, b); break;
      case 7: complex_pass<7, kAhead>(at.l1, at.ido, at.roots, a, b); break;
      case 8: complex_pass<8, kAhead>(at.l1, at.ido, at.roots, a, b); break;
      default: complex_pass<11, kAhead>(at.l1, at.ido, at.roots, a, b);
    }
    std::swap(a, b);
  }
  return a;
}

double* fourier_complex(const FourierPass* passes, int count, bool ahead, double* a, double* b) {
  Pair *x = reinterpret_cast<Pair*>(a), *y = reinterpret_cast<Pair*>(b);
  return reinterpret_cast<double*>(ahead ? complex_passes<true>(passes, count, x, y) : complex_passes<false>(passes, count, x, y));
}

// ---- Real numbers and half of their transform: r0, r1, i1, r2, i2 ... ------

// (a + ib) = conj(c + id) (e + if)
TURBO_INLINE void back_turned(Way& a, Way& b, double c, double d, const Way& e, const Way& f) {
  a = c * e + d * f;
  b = c * f - d * e;
}

template <int kRadix>
void real_ahead(i64 l1, i64 ido, const double* w, const Way* from, Way* to) {
  const auto cc = [&](i64 a, i64 b, i64 c) TURBO_LAMBDA -> const Way& { return from[a + ido * (b + l1 * c)]; };
  const auto ch = [&](i64 a, i64 b, i64 c) TURBO_LAMBDA -> Way& { return to[a + ido * (b + kRadix * c)]; };
  const auto root = [&](i64 x, i64 i) TURBO_LAMBDA { return w[i + x * (ido - 1)]; };
  constexpr double h = 0.707106781186547524400844362104849, taui = 0.8660254037844386467637231707529362;
  constexpr double c1 = 0.3090169943749474241022934171828191, s1 = 0.9510565162951535721164393333793821;
  constexpr double c2 = -0.8090169943749474241022934171828191, s2 = 0.5877852522924731291687059546390728;
  const i64 end = ido - 1;
  for (i64 k = 0; k < l1; ++k) {
    if constexpr (kRadix == 2) {
      const Way a = cc(0, k, 0), b = cc(0, k, 1);
      ch(0, 0, k) = a + b;
      ch(end, 1, k) = a - b;
    } else if constexpr (kRadix == 3) {
      const Way s = cc(0, k, 1) + cc(0, k, 2);
      ch(0, 0, k) = cc(0, k, 0) + s;
      ch(0, 2, k) = taui * (cc(0, k, 2) - cc(0, k, 1));
      ch(end, 1, k) = cc(0, k, 0) + -0.5 * s;
    } else if constexpr (kRadix == 4) {
      const Way t1 = cc(0, k, 3) + cc(0, k, 1), t2 = cc(0, k, 0) + cc(0, k, 2);
      ch(0, 2, k) = cc(0, k, 3) - cc(0, k, 1);
      ch(end, 1, k) = cc(0, k, 0) - cc(0, k, 2);
      ch(0, 0, k) = t2 + t1;
      ch(end, 3, k) = t2 - t1;
    } else {
      const Way r2 = cc(0, k, 4) + cc(0, k, 1), i5 = cc(0, k, 4) - cc(0, k, 1), r3 = cc(0, k, 3) + cc(0, k, 2), i4 = cc(0, k, 3) - cc(0, k, 2);
      ch(0, 0, k) = cc(0, k, 0) + r2 + r3;
      ch(end, 1, k) = cc(0, k, 0) + c1 * r2 + c2 * r3;
      ch(0, 2, k) = s1 * i5 + s2 * i4;
      ch(end, 3, k) = cc(0, k, 0) + c2 * r2 + c1 * r3;
      ch(0, 4, k) = s2 * i5 - s1 * i4;
    }
  }
  if constexpr (kRadix == 2 || kRadix == 4)
    if (ido % 2 == 0)
      for (i64 k = 0; k < l1; ++k) {
        if constexpr (kRadix == 2) {
          ch(0, 1, k) = -cc(end, k, 1);
          ch(end, 0, k) = cc(end, k, 0);
        } else {
          const Way ti = -h * (cc(end, k, 1) + cc(end, k, 3)), tr = h * (cc(end, k, 1) - cc(end, k, 3));
          ch(end, 0, k) = cc(end, k, 0) + tr;
          ch(end, 2, k) = cc(end, k, 0) - tr;
          ch(0, 3, k) = ti + cc(end, k, 2);
          ch(0, 1, k) = ti - cc(end, k, 2);
        }
      }
  if (ido <= 2) return;
  for (i64 k = 0; k < l1; ++k)
    for (i64 i = 2; i < ido; i += 2) {
      const i64 ic = ido - i;
      Way r[kRadix], m[kRadix];
      r[0] = cc(i - 1, k, 0), m[0] = cc(i, k, 0);
      for (int j = 1; j < kRadix; ++j) back_turned(r[j], m[j], root(j - 1, i - 2), root(j - 1, i - 1), cc(i - 1, k, j), cc(i, k, j));
      if constexpr (kRadix == 2) {
        ch(i - 1, 0, k) = r[0] + r[1];
        ch(ic - 1, 1, k) = r[0] - r[1];
        ch(i, 0, k) = m[1] + m[0];
        ch(ic, 1, k) = m[1] - m[0];
      } else if constexpr (kRadix == 3) {
        const Way sr = r[1] + r[2], si = m[1] + m[2], dr = m[1] - m[2], di = r[2] - r[1];
        ch(i - 1, 0, k) = r[0] + sr;
        ch(i, 0, k) = m[0] + si;
        const Way t2 = r[0] + -0.5 * sr, u2 = m[0] + -0.5 * si, t3 = taui * dr, u3 = taui * di;
        ch(i - 1, 2, k) = t2 + t3;
        ch(ic - 1, 1, k) = t2 - t3;
        ch(i, 2, k) = u3 + u2;
        ch(ic, 1, k) = u3 - u2;
      } else if constexpr (kRadix == 4) {
        const Way t1 = r[3] + r[1], t4 = r[3] - r[1], u1 = m[1] + m[3], u4 = m[1] - m[3];
        const Way t2 = r[0] + r[2], t3 = r[0] - r[2], u2 = m[0] + m[2], u3 = m[0] - m[2];
        ch(i - 1, 0, k) = t2 + t1;
        ch(ic - 1, 3, k) = t2 - t1;
        ch(i, 0, k) = u1 + u2;
        ch(ic, 3, k) = u1 - u2;
        ch(i - 1, 2, k) = t3 + u4;
        ch(ic - 1, 1, k) = t3 - u4;
        ch(i, 2, k) = t4 + u3;
        ch(ic, 1, k) = t4 - u3;
      } else {
        const Way r2 = r[1] + r[4], i5 = r[4] - r[1], i2 = m[1] + m[4], r5 = m[1] - m[4];
        const Way r3 = r[2] + r[3], i4 = r[3] - r[2], i3 = m[2] + m[3], r4 = m[2] - m[3];
        ch(i - 1, 0, k) = r[0] + r2 + r3;
        ch(i, 0, k) = m[0] + i2 + i3;
        const Way t2 = r[0] + c1 * r2 + c2 * r3, u2 = m[0] + c1 * i2 + c2 * i3, t3 = r[0] + c2 * r2 + c1 * r3, u3 = m[0] + c2 * i2 + c1 * i3;
        const Way t5 = s1 * r5 + s2 * r4, u5 = s1 * i5 + s2 * i4, t4 = s2 * r5 - s1 * r4, u4 = s2 * i5 - s1 * i4;
        ch(i - 1, 2, k) = t2 + t5;
        ch(ic - 1, 1, k) = t2 - t5;
        ch(i, 2, k) = u5 + u2;
        ch(ic, 1, k) = u5 - u2;
        ch(i - 1, 4, k) = t3 + t4;
        ch(ic - 1, 3, k) = t3 - t4;
        ch(i, 4, k) = u4 + u3;
        ch(ic, 3, k) = u4 - u3;
      }
    }
}

template <int kRadix>
void real_back(i64 l1, i64 ido, const double* w, const Way* from, Way* to) {
  const auto cc = [&](i64 a, i64 b, i64 c) TURBO_LAMBDA -> const Way& { return from[a + ido * (b + kRadix * c)]; };
  const auto ch = [&](i64 a, i64 b, i64 c) TURBO_LAMBDA -> Way& { return to[a + ido * (b + l1 * c)]; };
  const auto root = [&](i64 x, i64 i) TURBO_LAMBDA { return w[i + x * (ido - 1)]; };
  constexpr double root2 = 1.414213562373095048801688724209698, taui = 0.8660254037844386467637231707529362;
  constexpr double c1 = 0.3090169943749474241022934171828191, s1 = 0.9510565162951535721164393333793821;
  constexpr double c2 = -0.8090169943749474241022934171828191, s2 = 0.5877852522924731291687059546390728;
  const i64 end = ido - 1;
  for (i64 k = 0; k < l1; ++k) {
    if constexpr (kRadix == 2) {
      const Way a = cc(0, 0, k), b = cc(end, 1, k);
      ch(0, k, 0) = a + b;
      ch(0, k, 1) = a - b;
    } else if constexpr (kRadix == 3) {
      const Way t2 = 2.0 * cc(end, 1, k), r2 = cc(0, 0, k) + -0.5 * t2, i3 = 2.0 * taui * cc(0, 2, k);
      ch(0, k, 0) = cc(0, 0, k) + t2;
      ch(0, k, 2) = r2 + i3;
      ch(0, k, 1) = r2 - i3;
    } else if constexpr (kRadix == 4) {
      const Way t2 = cc(0, 0, k) + cc(end, 3, k), t1 = cc(0, 0, k) - cc(end, 3, k), t3 = 2.0 * cc(end, 1, k), t4 = 2.0 * cc(0, 2, k);
      ch(0, k, 0) = t2 + t3;
      ch(0, k, 2) = t2 - t3;
      ch(0, k, 3) = t1 + t4;
      ch(0, k, 1) = t1 - t4;
    } else {
      const Way i5 = cc(0, 2, k) + cc(0, 2, k), i4 = cc(0, 4, k) + cc(0, 4, k), r2 = cc(end, 1, k) + cc(end, 1, k), r3 = cc(end, 3, k) + cc(end, 3, k);
      ch(0, k, 0) = cc(0, 0, k) + r2 + r3;
      const Way a = cc(0, 0, k) + c1 * r2 + c2 * r3, b = cc(0, 0, k) + c2 * r2 + c1 * r3;
      Way five, four;
      // (five + i four) = conj(i5 + i i4) (s1 + i s2)
      five = i5 * s1 + i4 * s2;
      four = i5 * s2 - i4 * s1;
      ch(0, k, 4) = a + five;
      ch(0, k, 1) = a - five;
      ch(0, k, 3) = b + four;
      ch(0, k, 2) = b - four;
    }
  }
  if constexpr (kRadix == 2 || kRadix == 4)
    if (ido % 2 == 0)
      for (i64 k = 0; k < l1; ++k) {
        if constexpr (kRadix == 2) {
          ch(end, k, 0) = 2.0 * cc(end, 0, k);
          ch(end, k, 1) = -2.0 * cc(0, 1, k);
        } else {
          const Way i1 = cc(0, 3, k) + cc(0, 1, k), i2 = cc(0, 3, k) - cc(0, 1, k), r2 = cc(end, 0, k) + cc(end, 2, k), r1 = cc(end, 0, k) - cc(end, 2, k);
          ch(end, k, 0) = r2 + r2;
          ch(end, k, 1) = root2 * (r1 - i1);
          ch(end, k, 2) = i2 + i2;
          ch(end, k, 3) = -root2 * (r1 + i1);
        }
      }
  if (ido <= 2) return;
  for (i64 k = 0; k < l1; ++k)
    for (i64 i = 2; i < ido; i += 2) {
      const i64 ic = ido - i;
      Way r[kRadix], m[kRadix];
      if constexpr (kRadix == 2) {
        ch(i - 1, k, 0) = cc(i - 1, 0, k) + cc(ic - 1, 1, k);
        r[1] = cc(i - 1, 0, k) - cc(ic - 1, 1, k);
        m[1] = cc(i, 0, k) + cc(ic, 1, k);
        ch(i, k, 0) = cc(i, 0, k) - cc(ic, 1, k);
      } else if constexpr (kRadix == 3) {
        const Way t2 = cc(i - 1, 2, k) + cc(ic - 1, 1, k), u2 = cc(i, 2, k) - cc(ic, 1, k);
        const Way a = cc(i - 1, 0, k) + -0.5 * t2, b = cc(i, 0, k) + -0.5 * u2;
        ch(i - 1, k, 0) = cc(i - 1, 0, k) + t2;
        ch(i, k, 0) = cc(i, 0, k) + u2;
        const Way r3 = taui * (cc(i - 1, 2, k) - cc(ic - 1, 1, k)), i3 = taui * (cc(i, 2, k) + cc(ic, 1, k));
        r[2] = a + i3, r[1] = a - i3;
        m[1] = b + r3, m[2] = b - r3;
      } else if constexpr (kRadix == 4) {
        const Way t2 = cc(i - 1, 0, k) + cc(ic - 1, 3, k), t1 = cc(i - 1, 0, k) - cc(ic - 1, 3, k);
        const Way u1 = cc(i, 0, k) + cc(ic, 3, k), u2 = cc(i, 0, k) - cc(ic, 3, k);
        const Way t4 = cc(i, 2, k) + cc(ic, 1, k), u3 = cc(i, 2, k) - cc(ic, 1, k);
        const Way t3 = cc(i - 1, 2, k) + cc(ic - 1, 1, k), u4 = cc(i - 1, 2, k) - cc(ic - 1, 1, k);
        ch(i - 1, k, 0) = t2 + t3;
        r[2] = t2 - t3;
        ch(i, k, 0) = u2 + u3;
        m[2] = u2 - u3;
        r[3] = t1 + t4, r[1] = t1 - t4;
        m[1] = u1 + u4, m[3] = u1 - u4;
      } else {
        const Way t2 = cc(i - 1, 2, k) + cc(ic - 1, 1, k), t5 = cc(i - 1, 2, k) - cc(ic - 1, 1, k);
        const Way u5 = cc(i, 2, k) + cc(ic, 1, k), u2 = cc(i, 2, k) - cc(ic, 1, k);
        const Way t3 = cc(i - 1, 4, k) + cc(ic - 1, 3, k), t4 = cc(i - 1, 4, k) - cc(ic - 1, 3, k);
        const Way u4 = cc(i, 4, k) + cc(ic, 3, k), u3 = cc(i, 4, k) - cc(ic, 3, k);
        ch(i - 1, k, 0) = cc(i - 1, 0, k) + t2 + t3;
        ch(i, k, 0) = cc(i, 0, k) + u2 + u3;
        const Way a2 = cc(i - 1, 0, k) + c1 * t2 + c2 * t3, b2 = cc(i, 0, k) + c1 * u2 + c2 * u3;
        const Way a3 = cc(i - 1, 0, k) + c2 * t2 + c1 * t3, b3 = cc(i, 0, k) + c2 * u2 + c1 * u3;
        const Way r5 = t5 * s1 + t4 * s2, r4 = t5 * s2 - t4 * s1, i5 = u5 * s1 + u4 * s2, i4 = u5 * s2 - u4 * s1;
        r[3] = a3 + i4, r[2] = a3 - i4;
        m[2] = b3 + r4, m[3] = b3 - r4;
        r[4] = a2 + i5, r[1] = a2 - i5;
        m[1] = b2 + r5, m[4] = b2 - r5;
      }
      for (int j = 1; j < kRadix; ++j) back_turned(ch(i, k, j), ch(i - 1, k, j), root(j - 1, i - 2), root(j - 1, i - 1), m[j], r[j]);
    }
}

double* fourier_real(const FourierPass* passes, int count, bool ahead, double* a, double* b) {
  Way *x = reinterpret_cast<Way*>(a), *y = reinterpret_cast<Way*>(b);
  for (int p = 0; p < count; ++p) {
    const FourierPass& at = passes[ahead ? count - 1 - p : p];
    switch (at.radix) {
      case 2: (ahead ? real_ahead<2> : real_back<2>)(at.l1, at.ido, at.roots, x, y); break;
      case 3: (ahead ? real_ahead<3> : real_back<3>)(at.l1, at.ido, at.roots, x, y); break;
      case 4: (ahead ? real_ahead<4> : real_back<4>)(at.l1, at.ido, at.roots, x, y); break;
      default: (ahead ? real_ahead<5> : real_back<5>)(at.l1, at.ido, at.roots, x, y);
    }
    std::swap(x, y);
  }
  return reinterpret_cast<double*>(x);
}

// Real numbers as half as many complex ones: from the transform z of these to
// r0, r1, i1 ... of all n = 2 * half, and the way back.
void fourier_split(const double* from, i64 half, const double* roots, double* to) {
  const Pair* z = reinterpret_cast<const Pair*>(from);
  Way* y = reinterpret_cast<Way*>(to);
  y[0] = z[0].r + z[0].i;
  for (i64 i = 1, j = half - 1; i <= j; ++i, --j) {
    const Pair e{z[i].r + z[j].r, z[i].i - z[j].i}, d{z[i].i + z[j].i, z[j].r - z[i].r};
    const Pair o = times<true>(d, roots + 2 * i);
    const Pair low{0.5 * (e.r + o.r), 0.5 * (e.i + o.i)}, high{0.5 * (e.r - o.r), 0.5 * (o.i - e.i)};
    y[2 * i - 1] = low.r;
    y[2 * i] = low.i;
    y[2 * j - 1] = high.r;
    y[2 * j] = high.i;
  }
  y[2 * half - 1] = z[0].r - z[0].i;
}

void fourier_joined(const double* from, i64 half, const double* roots, double* to) {
  const Way* x = reinterpret_cast<const Way*>(from);
  Pair* z = reinterpret_cast<Pair*>(to);
  z[0] = {x[0] + x[2 * half - 1], x[0] - x[2 * half - 1]};
  for (i64 i = 1, j = half - 1; i <= j; ++i, --j) {
    const Pair a{x[2 * i - 1], x[2 * i]}, b{x[2 * j - 1], -x[2 * j]};
    const Pair e = a + b, o = times<false>(a - b, roots + 2 * i);
    z[i] = {e.r + -o.i, e.i + o.r};
    z[j] = {e.r + o.i, -e.i + o.r};
  }
}

// ---- To the lines side by side and back ------------------------------------

template <class F>
TURBO_INLINE Way of_ways(F&& f) {
#if defined(__AVX2__) && defined(__GNUC__)
  return Way{f(0), f(1), f(2), f(3)};
#else
  return Way{f(0), f(1)};
#endif
}

#if defined(__GNUC__) && defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector)
#define TURBO_SHUFFLES
#endif
#endif

TURBO_INLINE Way way_at(const double* p) {
  Way x;
  TURBO_COPY(&x, p, sizeof(Way));
  return x;
}
TURBO_INLINE void put_way(double* p, const Way& x) { TURBO_COPY(p, &x, sizeof(Way)); }

bool adjacent(const double* const* x, i64 apart) {
  for (i64 k = 1; k < kWays; ++k)
    if (x[k] != x[0] + k * apart) return false;
  return true;
}

// kWays numbers of kWays lines, turned around.
template <class Get, class Set>
TURBO_INLINE void crossed(Get&& get, Set&& set) {
#if defined(TURBO_SHUFFLES) && defined(__AVX2__)
  const Way a = get(0), b = get(1), c = get(2), d = get(3);
  const Way ab = __builtin_shufflevector(a, b, 0, 4, 2, 6), ba = __builtin_shufflevector(a, b, 1, 5, 3, 7);
  const Way cd = __builtin_shufflevector(c, d, 0, 4, 2, 6), dc = __builtin_shufflevector(c, d, 1, 5, 3, 7);
  set(0, __builtin_shufflevector(ab, cd, 0, 1, 4, 5));
  set(1, __builtin_shufflevector(ba, dc, 0, 1, 4, 5));
  set(2, __builtin_shufflevector(ab, cd, 2, 3, 6, 7));
  set(3, __builtin_shufflevector(ba, dc, 2, 3, 6, 7));
#elif defined(TURBO_SHUFFLES)
  const Way a = get(0), b = get(1);
  set(0, __builtin_shufflevector(a, b, 0, 2));
  set(1, __builtin_shufflevector(a, b, 1, 3));
#else
  Way in[kWays], out[kWays];
  for (i64 k = 0; k < kWays; ++k) in[k] = get(k);
  for (i64 k = 0; k < kWays; ++k)
    for (i64 j = 0; j < kWays; ++j) out[k][j] = in[j][k];
  for (i64 k = 0; k < kWays; ++k) set(k, out[k]);
#endif
}

// n real numbers of each line.
void fourier_read(const double* const* x, i64 step, i64 n, double* to) {
  Way* y = reinterpret_cast<Way*>(to);
  i64 j = 0;
  if (step == 1)
    for (; j + kWays <= n; j += kWays) crossed([&](i64 k) TURBO_LAMBDA { return way_at(x[k] + j); }, [&](i64 k, const Way& v) TURBO_LAMBDA { y[j + k] = v; });
  else if (adjacent(x, 1))
    for (; j < n; ++j) y[j] = way_at(x[0] + j * step);
  for (; j < n; ++j) y[j] = of_ways([&](i64 k) TURBO_LAMBDA { return x[k][j * step]; });
}

// n complex numbers of each line, which are `step` doubles apart.
void fourier_read_pairs(const double* const* x, i64 step, i64 n, bool conjugate, double* to) {
  if (step == 2 && !conjugate) return fourier_read(x, 1, 2 * n, to);
  Pair* y = reinterpret_cast<Pair*>(to);
  i64 j = 0;
#if defined(TURBO_SHUFFLES)
  if (adjacent(x, 2))
    for (; j < n; ++j) {
      const Way a = way_at(x[0] + j * step), b = way_at(x[0] + j * step + kWays);
#if defined(__AVX2__)
      const Way c = __builtin_shufflevector(a, b, 0, 1, 4, 5), d = __builtin_shufflevector(a, b, 2, 3, 6, 7);
      y[j] = {__builtin_shufflevector(c, d, 0, 4, 2, 6), __builtin_shufflevector(c, d, 1, 5, 3, 7)};
#else
      y[j] = {__builtin_shufflevector(a, b, 0, 2), __builtin_shufflevector(a, b, 1, 3)};
#endif
    }
#endif
  for (; j < n; ++j)
    y[j] = {of_ways([&](i64 k) TURBO_LAMBDA { return x[k][j * step]; }), of_ways([&](i64 k) TURBO_LAMBDA { return x[k][j * step + 1]; })};
  if (conjugate)
    for (j = 0; j < n; ++j) y[j].i = -y[j].i;
}

// All numbers less themselves are zero but for infinity and NaN.
TURBO_INLINE bool none_odd(const Way& odd) {
  double sum = 0;
  for (i64 k = 0; k < kWays; ++k) sum += odd[k];
  return sum == 0;
}

// Back to the lines, times a factor. False where a number is not finite.
bool fourier_write(const double* from, i64 n, double factor, double* const* x, i64 step) {
  const Way* y = reinterpret_cast<const Way*>(from);
  Way odd{};
  i64 j = 0;
  const auto next = [&](i64 at) TURBO_LAMBDA {
    const Way v = y[at] * factor;
    odd = odd + (v - v);
    return v;
  };
  if (step == 1)
    for (; j + kWays <= n; j += kWays) crossed([&](i64 k) TURBO_LAMBDA { return next(j + k); }, [&](i64 k, const Way& v) TURBO_LAMBDA { put_way(x[k] + j, v); });
  else if (adjacent(x, 1))
    for (; j < n; ++j) put_way(x[0] + j * step, next(j));
  for (; j < n; ++j) {
    const Way v = next(j);
    for (i64 k = 0; k < kWays; ++k) x[k][j * step] = v[k];
  }
  return none_odd(odd);
}

bool fourier_write_pairs(const double* from, i64 n, double factor, bool conjugate, double* const* x, i64 step) {
  if (step == 2 && !conjugate) return fourier_write(from, 2 * n, factor, x, 1);
  const Pair* y = reinterpret_cast<const Pair*>(from);
  Way odd{};
  const bool beside = adjacent(x, 2);
  for (i64 j = 0; j < n; ++j) {
    const Way r = y[j].r * factor, turned_i = y[j].i * factor, i = conjugate ? -turned_i : turned_i;
    odd = odd + (r - r) + (i - i);
#if defined(TURBO_SHUFFLES)
    if (beside) {
#if defined(__AVX2__)
      const Way a = __builtin_shufflevector(r, i, 0, 4, 2, 6), b = __builtin_shufflevector(r, i, 1, 5, 3, 7);
      put_way(x[0] + j * step, __builtin_shufflevector(a, b, 0, 1, 4, 5));
      put_way(x[0] + j * step + kWays, __builtin_shufflevector(a, b, 2, 3, 6, 7));
#else
      put_way(x[0] + j * step, __builtin_shufflevector(r, i, 0, 2));
      put_way(x[0] + j * step + kWays, __builtin_shufflevector(r, i, 1, 3));
#endif
      continue;
    }
#endif
    for (i64 k = 0; k < kWays; ++k) x[k][j * step] = r[k], x[k][j * step + 1] = i[k];
  }
  (void)beside;
  return none_odd(odd);
}

// Number j of line `first` + k times root j * (first + k), to `to` at
// k + apart * j.
void fourier_twist(const double* from, i64 n, i64 first, i64 lines, const FourierRoots& roots, bool ahead, bool all, double* to, i64 apart) {
  const Pair* y = reinterpret_cast<const Pair*>(from);
  for (i64 j = 0; j < n; ++j) {
    Pair z = y[j];
    if (j || all) {
      const double *low[kWays], *high[kWays];
      double side[kWays];
      for (i64 k = 0; k < kWays; ++k) {
        i64 at = j * (first + (k < lines ? k : 0));
        side[k] = 2 * at <= roots.count ? 1 : -1;
        if (2 * at > roots.count) at = roots.count - at;
        low[k] = roots.low + 2 * (at & roots.mask);
        high[k] = roots.high + 2 * (at >> roots.shift);
      }
      const Pair a{of_ways([&](i64 k) TURBO_LAMBDA { return low[k][0]; }), of_ways([&](i64 k) TURBO_LAMBDA { return low[k][1]; })};
      const Pair b{of_ways([&](i64 k) TURBO_LAMBDA { return high[k][0]; }), of_ways([&](i64 k) TURBO_LAMBDA { return high[k][1]; })};
      const Way s = of_ways([&](i64 k) TURBO_LAMBDA { return side[k]; });
      const Way r = a.r * b.r - a.i * b.i, i = (a.r * b.i + a.i * b.r) * s;
      z = ahead ? times<true>(z, r, i) : times<false>(z, r, i);
      if (first == 0 && !all) z.r[0] = y[j].r[0], z.i[0] = y[j].i[0];
    }
    double* at = to + 2 * apart * j;
    for (i64 k = 0; k < lines; ++k) at[2 * k] = z.r[k], at[2 * k + 1] = z.i[k];
  }
}

constexpr FourierLoops kFourier = {kWays, fourier_complex, fourier_real, fourier_split, fourier_joined, fourier_read, fourier_read_pairs, fourier_write, fourier_write_pairs, fourier_twist};

}  // namespace
}  // namespace turbosci

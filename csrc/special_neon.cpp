// The loops of special.inl for ARM64, whose processors all have FMA. Written,
// not measured: only TURBOSCI_SIMD=neon asks for them.
#include "special.h"

#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 28)
#include <arm_neon.h>

#define INLINE inline __attribute__((always_inline))
#define SPECIAL_LOOP special_neon

namespace turbosci {
namespace {
constexpr int kLanes = 4;  // two registers side by side
typedef double V __attribute__((vector_size(32)));
typedef long long M __attribute__((vector_size(32)));
struct Pair {
  float64x2_t a, b;
};
INLINE Pair apart(V x) {
  Pair p;
  __builtin_memcpy(&p, &x, sizeof p);
  return p;
}
INLINE V together(float64x2_t a, float64x2_t b) {
  const Pair p{a, b};
  V x;
  __builtin_memcpy(&x, &p, sizeof x);
  return x;
}
INLINE V fma(V a, V b, V c) {
  const Pair x = apart(a), y = apart(b), z = apart(c);
  return together(vfmaq_f64(z.a, x.a, y.a), vfmaq_f64(z.b, x.b, y.b));
}
INLINE V fnma(V a, V b, V c) {
  const Pair x = apart(a), y = apart(b), z = apart(c);
  return together(vfmsq_f64(z.a, x.a, y.a), vfmsq_f64(z.b, x.b, y.b));
}
INLINE V root(V x) {
  const Pair p = apart(x);
  return together(vsqrtq_f64(p.a), vsqrtq_f64(p.b));
}
INLINE unsigned bits(M m) {
  unsigned found = 0;
  for (int l = 0; l < kLanes; ++l) found |= static_cast<unsigned>(m[l] < 0) << l;
  return found;
}
}  // namespace
}  // namespace turbosci

#include "special.inl"
#else
namespace turbosci {
SpecialLoop special_neon(const char*) { return nullptr; }
}  // namespace turbosci
#endif

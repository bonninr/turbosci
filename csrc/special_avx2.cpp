// The loops of special.inl for AVX2 with FMA.
#include "special.h"

#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 28)
#include <immintrin.h>

#define INLINE inline __attribute__((always_inline))
#define SPECIAL_LOOP special_avx2

namespace turbosci {
namespace {
constexpr int kLanes = 4;
typedef double V __attribute__((vector_size(32)));
typedef long long M __attribute__((vector_size(32)));
INLINE V fma(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
INLINE V fnma(V a, V b, V c) { return _mm256_fnmadd_pd(a, b, c); }
INLINE V root(V a) { return _mm256_sqrt_pd(a); }
INLINE unsigned bits(M m) { return static_cast<unsigned>(_mm256_movemask_pd((__m256d)m)); }
}  // namespace
}  // namespace turbosci

#include "special.inl"
#else
namespace turbosci {
SpecialLoop special_avx2(const char*) { return nullptr; }
}  // namespace turbosci
#endif

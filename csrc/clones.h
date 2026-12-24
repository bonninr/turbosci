// Functions compiled twice, for AVX2 and for the baseline of the platform; the
// processor decides which one runs. What they call must be inline.
#pragma once

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && defined(__gnu_linux__)
#define TURBO_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define TURBO_CLONES
#endif
#if defined(__GNUC__)
#define TURBO_INLINE inline __attribute__((always_inline))
#define TURBO_LAMBDA __attribute__((always_inline))
#else
#define TURBO_INLINE __forceinline
#define TURBO_LAMBDA
#endif

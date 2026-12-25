// Sums in the order of numpy: blocks of up to 128 numbers with eight running
// sums, and halves of longer lines. numpy adds the result to 0.
#pragma once

#include "clones.h"
#include "image_loops.h"

namespace turbosci {

// The sum of f(i) for i from `lo` on, n of them.
template <class F>
TURBO_INLINE double block_sum(i64 lo, i64 n, F&& f) {
  if (n < 8) {
    double sum = -0.0;
    for (i64 i = 0; i < n; ++i) sum += f(lo + i);
    return sum;
  }
  double r[8];
  for (i64 k = 0; k < 8; ++k) r[k] = f(lo + k);
  i64 i = 8;
  for (; i < n - n % 8; i += 8)
    for (i64 k = 0; k < 8; ++k) r[k] += f(lo + i + k);
  double sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  for (; i < n; ++i) sum += f(lo + i);
  return sum;
}

// block(lo, n) gives the sum of a block; this adds up those of a line.
template <class Block>
double halves(i64 lo, i64 n, const Block& block) {
  if (n <= 128) return block(lo, n);
  i64 half = n / 2;
  half -= half % 8;
  return halves(lo, half, block) + halves(lo + half, n - half, block);
}

}  // namespace turbosci

// Double-double accumulation for reference dot products (about 106 significant bits). Host and device.
#pragma once
#include <cmath>
#ifdef __CUDACC__
#define DD_HD __host__ __device__
#else
#define DD_HD
#endif

struct DD { double hi, lo; };
DD_HD static inline DD two_sum(double a, double b) { double s = a + b, bb = s - a; return {s, (a - (s - bb)) + (b - bb)}; }
// acc + a*b, with the product error captured exactly by FMA
DD_HD static inline DD dd_add_prod(DD acc, double a, double b) {
  double p = a * b, pe = fma(a, b, -p);
  DD s = two_sum(acc.hi, p);
  double lo = s.lo + acc.lo + pe, hi = s.hi + lo;
  return {hi, lo - (hi - s.hi)};
}

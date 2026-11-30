// Checks the double-double dot product against __float128 on adversarial inputs (wide exponent range, cancellation).
#include <quadmath.h>
#include <cstdio>
#include <random>
#include "GPU_Roofline_Tools/utils/cuda/dd.h"

int main() {
  std::mt19937_64 g(7); std::normal_distribution<double> nd; std::uniform_real_distribution<double> ud(-0.5, 0.5);
  double worst = 0; int fails = 0;
  for (int trial = 0; trial < 200; trial++) {
    int K = 1 + (int)(g() % 20000); double phi = (trial % 5) * 2.0;
    DD acc{0, 0}; __float128 q = 0, mag = 0;
    for (int k = 0; k < K; k++) {
      double a = ud(g) * std::exp(phi * nd(g)), b = ud(g) * std::exp(phi * nd(g));
      if (trial % 7 == 0 && k % 2) { a = -a; }           // cancellation-heavy trials
      acc = dd_add_prod(acc, a, b); q += (__float128)a * b; mag += fabsq((__float128)a * b);
    }
    __float128 err = fabsq(((__float128)acc.hi + acc.lo) - q) / (mag > 0 ? mag : 1);
    double e = (double)err; if (e > worst) worst = e;
    if (e > 1e-28) fails++;   // a double-double dot product should stay far below 1e-28 relative to sum|ab|
  }
  printf("dd vs float128: worst scaled error %.3g over 200 trials; failures %d\n", worst, fails);
  return fails ? 1 : 0;
}

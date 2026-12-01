// fma2probe: why does FP16 SIMD32 V_FMA2 (a = fma(a, scalar, vectorC)) reach only ~89 % of peak?
// Variants differ only in which fma operands are kernel-argument scalars (S) or per-work-item vector loads (V).
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
enum { SS = 1, SV = 2, VV = 3, VS = 4 };  // (multiplier, addend): S = scalar kernel arg, V = vector from memory
template <typename T, int SG, int ILP, int VAR>
double run(sycl::queue &q, size_t ngroups, int iters, T *B, T *C, T s1, T s2, T *out) {
  const size_t wg = 512, n = wg * ngroups;
  double best = 0;
  for (int r = 0; r < 4; ++r) {
    auto e = q.parallel_for(sycl::nd_range<1>(n, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
      size_t i = it.get_global_id(0);
      T b = B[i], c = C[i];
      T m = (VAR == VV || VAR == VS) ? b : s1;
      T ad = (VAR == SV || VAR == VV) ? c : s2;
      T a[ILP];
#pragma unroll
      for (int k = 0; k < ILP; ++k) a[k] = b + T((float)k);
#pragma unroll 4
      for (int j = 0; j < iters; ++j) {
#pragma unroll
        for (int k = 0; k < ILP; ++k) a[k] = sycl::fma(a[k], m, ad);
      }
      T s = a[0];
#pragma unroll
      for (int k = 1; k < ILP; ++k) s += a[k];
      out[i] = s;
    });
    e.wait();
    double ns = e.template get_profiling_info<sycl::info::event_profiling::command_end>() - e.template get_profiling_info<sycl::info::event_profiling::command_start>();
    double tf = 2.0 * ILP * (double)iters * (double)n / ns / 1e3;
    if (r && tf > best) best = tf;
  }
  return best;
}
template <typename T, int SG, int ILP>
void row(sycl::queue &q, const char *name, size_t ng, int iters) {
  const size_t n = 512 * ng;
  T *B = sycl::malloc_device<T>(n, q), *C = sycl::malloc_device<T>(n, q), *out = sycl::malloc_device<T>(n, q);
  q.fill(B, T(0.5f), n).wait(); q.fill(C, T(0.5f), n).wait();
  T s1 = T(0.5f), s2 = T(0.5f);
  printf("%-6s SG%-2d ILP%-2d  SS(FMA1) %6.2f  SV(FMA2) %6.2f  VV(FMA3) %6.2f  VS %6.2f TF\n", name, SG, ILP,
         run<T, SG, ILP, SS>(q, ng, iters, B, C, s1, s2, out), run<T, SG, ILP, SV>(q, ng, iters, B, C, s1, s2, out),
         run<T, SG, ILP, VV>(q, ng, iters, B, C, s1, s2, out), run<T, SG, ILP, VS>(q, ng, iters, B, C, s1, s2, out));
  sycl::free(B, q); sycl::free(C, q); sycl::free(out, q);
}
int main(int argc, char **argv) {
  int dev = argc > 1 ? atoi(argv[1]) : 0;
  auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
  sycl::queue q(devs.at(dev), {sycl::property::queue::enable_profiling{}});
  using h = sycl::half;
  const size_t ng = 2048; const int it = 16384;
  row<h, 32, 4>(q, "half", ng, it);
  row<h, 32, 8>(q, "half", ng, it);
  row<h, 32, 16>(q, "half", ng, it);
  row<h, 16, 8>(q, "half", ng, it);
  row<h, 16, 16>(q, "half", ng, it);
  row<float, 16, 8>(q, "float", ng, it);
  row<float, 16, 16>(q, "float", ng, it);
  row<float, 32, 8>(q, "float", ng, it);
  row<float, 32, 16>(q, "float", ng, it);
}

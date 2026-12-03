// Latency-bound FP16 SIMD32 chain, same shape as GPU_Roofline_Tools V_FMA2 ILP 1: a = fma(a, s, c), s scalar argument, c per lane.
__attribute__((intel_reqd_sub_group_size(32)))
kernel void fma2(global half* A, half s, global const half* C, uint iters) {
  const uint gid = get_global_id(0);
  half a = A[gid];
  const half c = C[gid];
  #pragma unroll 4
  for (uint i = 0; i < iters; i++) a = fma(a, s, c);
  A[gid] = a;
}

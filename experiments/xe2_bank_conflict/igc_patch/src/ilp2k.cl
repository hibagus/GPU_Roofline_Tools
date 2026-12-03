// FP16 SIMD32 two-chain loop, same shape as GPU_Roofline_Tools V_FMA2 ILP 2: a_k = fma(a_k, s, c), s scalar argument, c per lane.
__attribute__((intel_reqd_sub_group_size(32)))
kernel void fma2(global half* A, half s, global const half* C, uint iters) {
  const uint gid = get_global_id(0);
  half a0 = A[gid];
  half a1 = a0 + (half)1;
  const half c = C[gid];
  #pragma unroll 4
  for (uint i = 0; i < iters; i++) { a0 = fma(a0, s, c); a1 = fma(a1, s, c); }
  A[gid] = a0 + a1;
}

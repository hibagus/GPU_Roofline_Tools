#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// FP16 VS form: a = fma(a, c, s): same as fma2.cl with multiplier and addend swapped (addend = scalar kernel argument).
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void fma2(__global half* A, half s, __global const half* C, uint iters) {
    size_t i = get_global_id(0);
    half c = C[i];
    half a0 = A[i], a1 = a0 + (half)1, a2 = a0 + (half)2, a3 = a0 + (half)3,
         a4 = a0 + (half)4, a5 = a0 + (half)5, a6 = a0 + (half)6, a7 = a0 + (half)7;
    for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
        for (int u = 0; u < 4; ++u) {
            a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s);
            a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s);
        }
    }
    A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

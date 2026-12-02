#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_SS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_SS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_SV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_SV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_VV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_VV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_VS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_VS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_SS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_SS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_SV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_SV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_VV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_VV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_VS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_VS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_SS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_SS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_SV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_SV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_VV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_VV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_VS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_VS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_SS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_SS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_SV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_SV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_VV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_VV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_VS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_VS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_SS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_SS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_SV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_SV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_VV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_VV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_VS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_VS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_SS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_SS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_SV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_SV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_VV(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_VV_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_VS(__global const half* B, __global const half* C, __global half* out, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_VS_pad(__global const half* B, __global const half* C, __global half* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, half s1, half s2, int iters) {
  size_t i = get_global_id(0);
  half b = B[i], c = C[i];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (half)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (half)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_SS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_SS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_SV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_SV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_VV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_VV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_VS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_VS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_SS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_SS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_SV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_SV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_VV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_VV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_VS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_VS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_SS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_SS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_SV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_SV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_VV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_VV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_VS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_VS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_SS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_SS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_SV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_SV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_VV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_VV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_VS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_VS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_SS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_SS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_SV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_SV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_VV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_VV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_VS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_VS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_SS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_SS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_SV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_SV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_VV(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_VV_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_VS(__global const float* B, __global const float* C, __global float* out, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_VS_pad(__global const float* B, __global const float* C, __global float* out, ulong p0, ulong p1, ulong p2, ulong p3, ulong p4, ulong p5, ulong p6, ulong p7, float s1, float s2, int iters) {
  size_t i = get_global_id(0);
  float b = B[i], c = C[i];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; ++k) a[k] = b + (float)k;
  #pragma unroll 4
  for (int j = 0; j < iters; ++j) {
    #pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], b, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; ++k) s += a[k];
  out[i] = s + (float)(p0 + p7);
}

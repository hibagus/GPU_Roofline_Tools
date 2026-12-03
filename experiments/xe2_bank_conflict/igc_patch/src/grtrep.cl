#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define NUM_LOOPS 67108864
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_half_sg16_ilp1(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_half_sg16_ilp2(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_half_sg16_ilp4(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_half_sg16_ilp8(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_half_sg16_ilp16(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_half_sg32_ilp1(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_half_sg32_ilp2(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_half_sg32_ilp4(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_half_sg32_ilp8(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_half_sg32_ilp16(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], s1, s2);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_float_sg16_ilp1(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_float_sg16_ilp2(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_float_sg16_ilp4(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_float_sg16_ilp8(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma1_float_sg16_ilp16(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_float_sg32_ilp1(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_float_sg32_ilp2(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_float_sg32_ilp4(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_float_sg32_ilp8(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma1_float_sg32_ilp16(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], s1, s2);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_half_sg16_ilp1(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_half_sg16_ilp2(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_half_sg16_ilp4(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_half_sg16_ilp8(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_half_sg16_ilp16(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_half_sg32_ilp1(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_half_sg32_ilp2(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_half_sg32_ilp4(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_half_sg32_ilp8(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_half_sg32_ilp16(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half c = C[gid];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], s1, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_float_sg16_ilp1(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_float_sg16_ilp2(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_float_sg16_ilp4(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_float_sg16_ilp8(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma2_float_sg16_ilp16(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_float_sg32_ilp1(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_float_sg32_ilp2(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_float_sg32_ilp4(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_float_sg32_ilp8(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma2_float_sg32_ilp16(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float c = C[gid];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], s1, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_half_sg16_ilp1(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_half_sg16_ilp2(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_half_sg16_ilp4(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_half_sg16_ilp8(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_half_sg16_ilp16(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_half_sg32_ilp1(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_half_sg32_ilp2(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_half_sg32_ilp4(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_half_sg32_ilp8(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_half_sg32_ilp16(global half* A, global const half* B, global const half* C, half s1, half s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const half a0 = A[gid];  const half b = B[gid];  const half c = C[gid];
  half a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (half)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], b, c);
  }
  half s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_float_sg16_ilp1(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_float_sg16_ilp2(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_float_sg16_ilp4(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_float_sg16_ilp8(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(16)))
kernel void g_fma3_float_sg16_ilp16(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_float_sg32_ilp1(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[1];
  #pragma unroll
  for (int k = 0; k < 1; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 1); iter++) {
    #pragma unroll
    for (int k = 0; k < 1; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 1; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_float_sg32_ilp2(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 2); iter++) {
    #pragma unroll
    for (int k = 0; k < 2; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 2; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_float_sg32_ilp4(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 4); iter++) {
    #pragma unroll
    for (int k = 0; k < 4; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 4; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_float_sg32_ilp8(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[8];
  #pragma unroll
  for (int k = 0; k < 8; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 8); iter++) {
    #pragma unroll
    for (int k = 0; k < 8; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 8; k++) s = s + a[k];
  A[gid] = s;
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void g_fma3_float_sg32_ilp16(global float* A, global const float* B, global const float* C, float s1, float s2, uint unused) {
  const uint gid = (uint)get_global_id(0);
  const float a0 = A[gid];  const float b = B[gid];  const float c = C[gid];
  float a[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) a[k] = a0 + (float)(float)k;
  #pragma unroll 4
  for (uint iter = 0; iter < (uint)(NUM_LOOPS / 16); iter++) {
    #pragma unroll
    for (int k = 0; k < 16; k++) a[k] = fma(a[k], b, c);
  }
  float s = a[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) s = s + a[k];
  A[gid] = s;
}

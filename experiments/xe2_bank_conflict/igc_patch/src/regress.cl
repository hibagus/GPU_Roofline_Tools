#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
// saxpy-style streaming loop with a scalar argument
__kernel void saxpy_loop(__global float* y, __global const float* x, float alpha, uint n, uint stride) {
  size_t i = get_global_id(0);
  float acc = y[i];
  for (uint k = 0; k < n; ++k) acc = fma(alpha, x[i + k * stride], acc);
  y[i] = acc;
}
// Horner polynomial with scalar coefficients (kernel args)
__kernel void horner(__global float* out, __global const float* in, float c0, float c1, float c2, float c3, float c4, float c5, float c6, float c7, uint iters) {
  size_t i = get_global_id(0); float x = in[i]; float p = 0.f;
  for (uint k = 0; k < iters; ++k) { p = fma(p, x, c7); p = fma(p, x, c6); p = fma(p, x, c5); p = fma(p, x, c4); p = fma(p, x, c3); p = fma(p, x, c2); p = fma(p, x, c1); p = fma(p, x, c0); x = p; }
  out[i] = p;
}
// Register-blocked GEMM, 8x4 per work-item, alpha/beta scalars
__kernel void gemm_rb(__global float* C, __global const float* A, __global const float* B, uint M, uint N, uint K, float alpha, float beta) {
  uint r0 = get_global_id(1) * 8, c0 = get_global_id(0) * 4;
  float acc[8][4];
  for (int i = 0; i < 8; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  for (uint k = 0; k < K; ++k) {
    float b[4]; for (int j = 0; j < 4; ++j) b[j] = B[k * N + c0 + j];
    for (int i = 0; i < 8; ++i) { float a = A[(r0 + i) * K + k]; for (int j = 0; j < 4; ++j) acc[i][j] = fma(a, b[j], acc[i][j]); }
  }
  for (int i = 0; i < 8; ++i) for (int j = 0; j < 4; ++j) { uint idx = (r0 + i) * N + c0 + j; C[idx] = fma(alpha, acc[i][j], beta * C[idx]); }
}
// High register pressure: 48 chains, float, sub-group 32 (2 GRFs each), scalar multiplier
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void pressure48(__global float* A, float s, __global const float* Cc, uint iters) {
  size_t i = get_global_id(0); float c = Cc[i]; float a[48];
  for (int k = 0; k < 48; ++k) a[k] = A[i] + (float)k;
  for (uint t = 0; t < iters; ++t) {
#pragma unroll
    for (int k = 0; k < 48; ++k) a[k] = fma(a[k], s, c);
  }
  float r = 0.f; for (int k = 0; k < 48; ++k) r += a[k]; A[i] = r;
}
// Half, sub-group 32, 64 chains, both scalar multiplier and vector addend, plus per-iteration loads
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void pressure64h(__global half* A, half s, __global const half* Cc, uint iters) {
  size_t i = get_global_id(0); half c = Cc[i]; half a[64];
  for (int k = 0; k < 64; ++k) a[k] = A[i] + (half)k;
  for (uint t = 0; t < iters; ++t) {
    half d = Cc[i + t];
#pragma unroll
    for (int k = 0; k < 64; ++k) a[k] = fma(a[k], s, c + d);
  }
  half r = 0; for (int k = 0; k < 64; ++k) r += a[k]; A[i] = r;
}
// FP64 chains with a scalar
__kernel void dfma16(__global double* A, double s, __global const double* Cc, uint iters) {
  size_t i = get_global_id(0); double c = Cc[i]; double a[16];
  for (int k = 0; k < 16; ++k) a[k] = A[i] + (double)k;
  for (uint t = 0; t < iters; ++t) {
#pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = fma(a[k], s, c);
  }
  double r = 0; for (int k = 0; k < 16; ++k) r += a[k]; A[i] = r;
}
// Local-id based (payload vector precolored) mad: uses get_local_id directly in mads
__kernel void lid_mad(__global float* out, float s, uint iters) {
  float x = (float)get_local_id(0); float acc = 0.f;
  for (uint t = 0; t < iters; ++t) { acc = fma(x, s, acc); x = fma(x, acc, s); }
  out[get_global_id(0)] = acc + x;
}

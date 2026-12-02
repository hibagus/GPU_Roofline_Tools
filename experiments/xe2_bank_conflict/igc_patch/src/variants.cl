#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_SV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_VS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_SS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp4_VV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_SV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c); a4 = fma(a4, s, c); a5 = fma(a5, s, c); a6 = fma(a6, s, c); a7 = fma(a7, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_VS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s); a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_SS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t); a4 = fma(a4, s, t); a5 = fma(a5, s, t); a6 = fma(a6, s, t); a7 = fma(a7, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp8_VV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d); a4 = fma(a4, c, d); a5 = fma(a5, c, d); a6 = fma(a6, c, d); a7 = fma(a7, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_SV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  half a8 = a0 + (half)8;
  half a9 = a0 + (half)9;
  half a10 = a0 + (half)10;
  half a11 = a0 + (half)11;
  half a12 = a0 + (half)12;
  half a13 = a0 + (half)13;
  half a14 = a0 + (half)14;
  half a15 = a0 + (half)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c); a4 = fma(a4, s, c); a5 = fma(a5, s, c); a6 = fma(a6, s, c); a7 = fma(a7, s, c); a8 = fma(a8, s, c); a9 = fma(a9, s, c); a10 = fma(a10, s, c); a11 = fma(a11, s, c); a12 = fma(a12, s, c); a13 = fma(a13, s, c); a14 = fma(a14, s, c); a15 = fma(a15, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_VS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  half a8 = a0 + (half)8;
  half a9 = a0 + (half)9;
  half a10 = a0 + (half)10;
  half a11 = a0 + (half)11;
  half a12 = a0 + (half)12;
  half a13 = a0 + (half)13;
  half a14 = a0 + (half)14;
  half a15 = a0 + (half)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s); a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s); a8 = fma(a8, c, s); a9 = fma(a9, c, s); a10 = fma(a10, c, s); a11 = fma(a11, c, s); a12 = fma(a12, c, s); a13 = fma(a13, c, s); a14 = fma(a14, c, s); a15 = fma(a15, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_SS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  half a8 = a0 + (half)8;
  half a9 = a0 + (half)9;
  half a10 = a0 + (half)10;
  half a11 = a0 + (half)11;
  half a12 = a0 + (half)12;
  half a13 = a0 + (half)13;
  half a14 = a0 + (half)14;
  half a15 = a0 + (half)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t); a4 = fma(a4, s, t); a5 = fma(a5, s, t); a6 = fma(a6, s, t); a7 = fma(a7, s, t); a8 = fma(a8, s, t); a9 = fma(a9, s, t); a10 = fma(a10, s, t); a11 = fma(a11, s, t); a12 = fma(a12, s, t); a13 = fma(a13, s, t); a14 = fma(a14, s, t); a15 = fma(a15, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_half_sg16_ilp16_VV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  half a8 = a0 + (half)8;
  half a9 = a0 + (half)9;
  half a10 = a0 + (half)10;
  half a11 = a0 + (half)11;
  half a12 = a0 + (half)12;
  half a13 = a0 + (half)13;
  half a14 = a0 + (half)14;
  half a15 = a0 + (half)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d); a4 = fma(a4, c, d); a5 = fma(a5, c, d); a6 = fma(a6, c, d); a7 = fma(a7, c, d); a8 = fma(a8, c, d); a9 = fma(a9, c, d); a10 = fma(a10, c, d); a11 = fma(a11, c, d); a12 = fma(a12, c, d); a13 = fma(a13, c, d); a14 = fma(a14, c, d); a15 = fma(a15, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_SV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_VS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_SS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp4_VV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_SV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c); a4 = fma(a4, s, c); a5 = fma(a5, s, c); a6 = fma(a6, s, c); a7 = fma(a7, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_VS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s); a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_SS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t); a4 = fma(a4, s, t); a5 = fma(a5, s, t); a6 = fma(a6, s, t); a7 = fma(a7, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp8_VV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d); a4 = fma(a4, c, d); a5 = fma(a5, c, d); a6 = fma(a6, c, d); a7 = fma(a7, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_SV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  half a8 = a0 + (half)8;
  half a9 = a0 + (half)9;
  half a10 = a0 + (half)10;
  half a11 = a0 + (half)11;
  half a12 = a0 + (half)12;
  half a13 = a0 + (half)13;
  half a14 = a0 + (half)14;
  half a15 = a0 + (half)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c); a4 = fma(a4, s, c); a5 = fma(a5, s, c); a6 = fma(a6, s, c); a7 = fma(a7, s, c); a8 = fma(a8, s, c); a9 = fma(a9, s, c); a10 = fma(a10, s, c); a11 = fma(a11, s, c); a12 = fma(a12, s, c); a13 = fma(a13, s, c); a14 = fma(a14, s, c); a15 = fma(a15, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_VS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  half a8 = a0 + (half)8;
  half a9 = a0 + (half)9;
  half a10 = a0 + (half)10;
  half a11 = a0 + (half)11;
  half a12 = a0 + (half)12;
  half a13 = a0 + (half)13;
  half a14 = a0 + (half)14;
  half a15 = a0 + (half)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s); a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s); a8 = fma(a8, c, s); a9 = fma(a9, c, s); a10 = fma(a10, c, s); a11 = fma(a11, c, s); a12 = fma(a12, c, s); a13 = fma(a13, c, s); a14 = fma(a14, c, s); a15 = fma(a15, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_SS(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  half a8 = a0 + (half)8;
  half a9 = a0 + (half)9;
  half a10 = a0 + (half)10;
  half a11 = a0 + (half)11;
  half a12 = a0 + (half)12;
  half a13 = a0 + (half)13;
  half a14 = a0 + (half)14;
  half a15 = a0 + (half)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t); a4 = fma(a4, s, t); a5 = fma(a5, s, t); a6 = fma(a6, s, t); a7 = fma(a7, s, t); a8 = fma(a8, s, t); a9 = fma(a9, s, t); a10 = fma(a10, s, t); a11 = fma(a11, s, t); a12 = fma(a12, s, t); a13 = fma(a13, s, t); a14 = fma(a14, s, t); a15 = fma(a15, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_half_sg32_ilp16_VV(__global half* A, half s, half t, __global const half* C, __global const half* D, uint iters) {
  size_t i = get_global_id(0); half c = C[i]; half d = D[i]; half a0 = A[i];
  half a1 = a0 + (half)1;
  half a2 = a0 + (half)2;
  half a3 = a0 + (half)3;
  half a4 = a0 + (half)4;
  half a5 = a0 + (half)5;
  half a6 = a0 + (half)6;
  half a7 = a0 + (half)7;
  half a8 = a0 + (half)8;
  half a9 = a0 + (half)9;
  half a10 = a0 + (half)10;
  half a11 = a0 + (half)11;
  half a12 = a0 + (half)12;
  half a13 = a0 + (half)13;
  half a14 = a0 + (half)14;
  half a15 = a0 + (half)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d); a4 = fma(a4, c, d); a5 = fma(a5, c, d); a6 = fma(a6, c, d); a7 = fma(a7, c, d); a8 = fma(a8, c, d); a9 = fma(a9, c, d); a10 = fma(a10, c, d); a11 = fma(a11, c, d); a12 = fma(a12, c, d); a13 = fma(a13, c, d); a14 = fma(a14, c, d); a15 = fma(a15, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_SV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_VS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_SS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp4_VV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_SV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c); a4 = fma(a4, s, c); a5 = fma(a5, s, c); a6 = fma(a6, s, c); a7 = fma(a7, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_VS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s); a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_SS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t); a4 = fma(a4, s, t); a5 = fma(a5, s, t); a6 = fma(a6, s, t); a7 = fma(a7, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp8_VV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d); a4 = fma(a4, c, d); a5 = fma(a5, c, d); a6 = fma(a6, c, d); a7 = fma(a7, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_SV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  float a8 = a0 + (float)8;
  float a9 = a0 + (float)9;
  float a10 = a0 + (float)10;
  float a11 = a0 + (float)11;
  float a12 = a0 + (float)12;
  float a13 = a0 + (float)13;
  float a14 = a0 + (float)14;
  float a15 = a0 + (float)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c); a4 = fma(a4, s, c); a5 = fma(a5, s, c); a6 = fma(a6, s, c); a7 = fma(a7, s, c); a8 = fma(a8, s, c); a9 = fma(a9, s, c); a10 = fma(a10, s, c); a11 = fma(a11, s, c); a12 = fma(a12, s, c); a13 = fma(a13, s, c); a14 = fma(a14, s, c); a15 = fma(a15, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_VS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  float a8 = a0 + (float)8;
  float a9 = a0 + (float)9;
  float a10 = a0 + (float)10;
  float a11 = a0 + (float)11;
  float a12 = a0 + (float)12;
  float a13 = a0 + (float)13;
  float a14 = a0 + (float)14;
  float a15 = a0 + (float)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s); a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s); a8 = fma(a8, c, s); a9 = fma(a9, c, s); a10 = fma(a10, c, s); a11 = fma(a11, c, s); a12 = fma(a12, c, s); a13 = fma(a13, c, s); a14 = fma(a14, c, s); a15 = fma(a15, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_SS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  float a8 = a0 + (float)8;
  float a9 = a0 + (float)9;
  float a10 = a0 + (float)10;
  float a11 = a0 + (float)11;
  float a12 = a0 + (float)12;
  float a13 = a0 + (float)13;
  float a14 = a0 + (float)14;
  float a15 = a0 + (float)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t); a4 = fma(a4, s, t); a5 = fma(a5, s, t); a6 = fma(a6, s, t); a7 = fma(a7, s, t); a8 = fma(a8, s, t); a9 = fma(a9, s, t); a10 = fma(a10, s, t); a11 = fma(a11, s, t); a12 = fma(a12, s, t); a13 = fma(a13, s, t); a14 = fma(a14, s, t); a15 = fma(a15, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_float_sg16_ilp16_VV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  float a8 = a0 + (float)8;
  float a9 = a0 + (float)9;
  float a10 = a0 + (float)10;
  float a11 = a0 + (float)11;
  float a12 = a0 + (float)12;
  float a13 = a0 + (float)13;
  float a14 = a0 + (float)14;
  float a15 = a0 + (float)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d); a4 = fma(a4, c, d); a5 = fma(a5, c, d); a6 = fma(a6, c, d); a7 = fma(a7, c, d); a8 = fma(a8, c, d); a9 = fma(a9, c, d); a10 = fma(a10, c, d); a11 = fma(a11, c, d); a12 = fma(a12, c, d); a13 = fma(a13, c, d); a14 = fma(a14, c, d); a15 = fma(a15, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_SV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_VS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_SS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp4_VV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_SV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c); a4 = fma(a4, s, c); a5 = fma(a5, s, c); a6 = fma(a6, s, c); a7 = fma(a7, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_VS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s); a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_SS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t); a4 = fma(a4, s, t); a5 = fma(a5, s, t); a6 = fma(a6, s, t); a7 = fma(a7, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp8_VV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d); a4 = fma(a4, c, d); a5 = fma(a5, c, d); a6 = fma(a6, c, d); a7 = fma(a7, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_SV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  float a8 = a0 + (float)8;
  float a9 = a0 + (float)9;
  float a10 = a0 + (float)10;
  float a11 = a0 + (float)11;
  float a12 = a0 + (float)12;
  float a13 = a0 + (float)13;
  float a14 = a0 + (float)14;
  float a15 = a0 + (float)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, c); a1 = fma(a1, s, c); a2 = fma(a2, s, c); a3 = fma(a3, s, c); a4 = fma(a4, s, c); a5 = fma(a5, s, c); a6 = fma(a6, s, c); a7 = fma(a7, s, c); a8 = fma(a8, s, c); a9 = fma(a9, s, c); a10 = fma(a10, s, c); a11 = fma(a11, s, c); a12 = fma(a12, s, c); a13 = fma(a13, s, c); a14 = fma(a14, s, c); a15 = fma(a15, s, c);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_VS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  float a8 = a0 + (float)8;
  float a9 = a0 + (float)9;
  float a10 = a0 + (float)10;
  float a11 = a0 + (float)11;
  float a12 = a0 + (float)12;
  float a13 = a0 + (float)13;
  float a14 = a0 + (float)14;
  float a15 = a0 + (float)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, s); a1 = fma(a1, c, s); a2 = fma(a2, c, s); a3 = fma(a3, c, s); a4 = fma(a4, c, s); a5 = fma(a5, c, s); a6 = fma(a6, c, s); a7 = fma(a7, c, s); a8 = fma(a8, c, s); a9 = fma(a9, c, s); a10 = fma(a10, c, s); a11 = fma(a11, c, s); a12 = fma(a12, c, s); a13 = fma(a13, c, s); a14 = fma(a14, c, s); a15 = fma(a15, c, s);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_SS(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  float a8 = a0 + (float)8;
  float a9 = a0 + (float)9;
  float a10 = a0 + (float)10;
  float a11 = a0 + (float)11;
  float a12 = a0 + (float)12;
  float a13 = a0 + (float)13;
  float a14 = a0 + (float)14;
  float a15 = a0 + (float)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, s, t); a1 = fma(a1, s, t); a2 = fma(a2, s, t); a3 = fma(a3, s, t); a4 = fma(a4, s, t); a5 = fma(a5, s, t); a6 = fma(a6, s, t); a7 = fma(a7, s, t); a8 = fma(a8, s, t); a9 = fma(a9, s, t); a10 = fma(a10, s, t); a11 = fma(a11, s, t); a12 = fma(a12, s, t); a13 = fma(a13, s, t); a14 = fma(a14, s, t); a15 = fma(a15, s, t);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void k_float_sg32_ilp16_VV(__global float* A, float s, float t, __global const float* C, __global const float* D, uint iters) {
  size_t i = get_global_id(0); float c = C[i]; float d = D[i]; float a0 = A[i];
  float a1 = a0 + (float)1;
  float a2 = a0 + (float)2;
  float a3 = a0 + (float)3;
  float a4 = a0 + (float)4;
  float a5 = a0 + (float)5;
  float a6 = a0 + (float)6;
  float a7 = a0 + (float)7;
  float a8 = a0 + (float)8;
  float a9 = a0 + (float)9;
  float a10 = a0 + (float)10;
  float a11 = a0 + (float)11;
  float a12 = a0 + (float)12;
  float a13 = a0 + (float)13;
  float a14 = a0 + (float)14;
  float a15 = a0 + (float)15;
  for (uint k = 0; k < iters; ++k) {
#pragma unroll 4
    for (int u = 0; u < 4; ++u) {
      a0 = fma(a0, c, d); a1 = fma(a1, c, d); a2 = fma(a2, c, d); a3 = fma(a3, c, d); a4 = fma(a4, c, d); a5 = fma(a5, c, d); a6 = fma(a6, c, d); a7 = fma(a7, c, d); a8 = fma(a8, c, d); a9 = fma(a9, c, d); a10 = fma(a10, c, d); a11 = fma(a11, c, d); a12 = fma(a12, c, d); a13 = fma(a13, c, d); a14 = fma(a14, c, d); a15 = fma(a15, c, d);
    }
  }
  A[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
}

#pragma once
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <cstdint>

// oneMKL BLAS GEMM entry points for Intel ARC Pro B70.
// Each function runs NUM_LOOPS_BLAS GEMM iterations on a M×N×K problem,
// accumulating per-iteration timing with std::chrono (same pattern as rocBLAS).
//
// dim_M, dim_N, dim_K: GEMM dimensions (C[M×N] = A[M×K] × B[K×N])

// FP32 multiply/accumulate (SGEMM)
metrics onemkl_launch_fp32_fp32(uint64_t dim_M, uint64_t dim_N, uint64_t dim_K);

// FP16 multiply, FP32 accumulate
metrics onemkl_launch_fp16_fp32(uint64_t dim_M, uint64_t dim_N, uint64_t dim_K);

// BF16 multiply, FP32 accumulate
metrics onemkl_launch_bf16_fp32(uint64_t dim_M, uint64_t dim_N, uint64_t dim_K);

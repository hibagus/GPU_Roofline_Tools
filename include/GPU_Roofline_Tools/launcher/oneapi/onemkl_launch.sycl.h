#pragma once
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <cstdint>
#include <string>

// oneMKL BLAS GEMM entry point for Intel Arc Pro B70.
// C[M x N] = A[M x K] x B[K x N], row-major, no transposes. A GEMV is run as N = 1 (as in the ROCm sweep).
// mult/accum/scale use the ROCm benchmark's names: mult = A/B type, accum = C type, scale = alpha/beta type.
// Runs one warm-up call, then at least `iters` timed calls, continuing until the summed time reaches
// min_time_s; per-call std::chrono timing summed, as in the rocBLAS/hipBLASLt launchers.
metrics onemkl_launch_gemm(const std::string& mult, const std::string& accum, const std::string& scale,
                           uint64_t dim_M, uint64_t dim_N, uint64_t dim_K,
                           uint32_t iters, double min_time_s);

#include <chrono>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <oneapi/mkl/blas.hpp>

#include <GPU_Roofline_Tools/launcher/oneapi/onemkl_launch.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/oneapi/syclcheck.sycl.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <GPU_Roofline_Tools/utils/common/global.h>

// Template covers FP32→FP32, FP16→FP32, and BF16→FP32 GEMM.
// For mixed-precision overloads alpha/beta are always float.
template<typename TMul, typename TAcc>
static metrics onemkl_launch(uint64_t dim_M, uint64_t dim_N, uint64_t dim_K)
{
    sycl::queue& q = getSYCLQueue();

    TMul* dev_A = sycl::malloc_device<TMul>(dim_M * dim_K, q);
    TMul* dev_B = sycl::malloc_device<TMul>(dim_K * dim_N, q);
    TAcc* dev_C = sycl::malloc_device<TAcc>(dim_M * dim_N, q);

    const TAcc alpha = static_cast<TAcc>(1.0);
    const TAcc beta  = static_cast<TAcc>(0.0);

    // Warmup
    oneapi::mkl::blas::row_major::gemm(
        q,
        oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
        (int64_t)dim_M, (int64_t)dim_N, (int64_t)dim_K,
        alpha, dev_A, (int64_t)dim_K,
               dev_B, (int64_t)dim_N,
        beta,  dev_C, (int64_t)dim_N).wait();

    // Timed iterations — matches rocBLAS timing pattern: per-call chrono, summed.
    double gpu_elapsed_time_ms = 0.0;
    for (int iter = 0; iter < NUM_LOOPS_BLAS; iter++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        oneapi::mkl::blas::row_major::gemm(
            q,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            (int64_t)dim_M, (int64_t)dim_N, (int64_t)dim_K,
            alpha, dev_A, (int64_t)dim_K,
                   dev_B, (int64_t)dim_N,
            beta,  dev_C, (int64_t)dim_N).wait();
        auto t1 = std::chrono::high_resolution_clock::now();
        gpu_elapsed_time_ms +=
            (double)std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()
            / 1000.0;
    }

    sycl::free(dev_A, q);
    sycl::free(dev_B, q);
    sycl::free(dev_C, q);

    metrics run_metrics;
    run_metrics.n_iter   = NUM_LOOPS_BLAS;
    run_metrics.n_thread = 0;
    run_metrics.n_wg     = 0;
    run_metrics.n_wf     = 0;
    run_metrics.wf_size  = 0;
    run_metrics.wg_size  = 0;
    run_metrics.time_ms  = gpu_elapsed_time_ms;

    run_metrics.avg_clock   = 0;
    run_metrics.max_clock   = 0;
    run_metrics.min_clock   = 0;
    run_metrics.stdev_clock = 0;

    run_metrics.n_flops = (uint64_t)(2 * dim_M * dim_K * dim_N) * NUM_LOOPS_BLAS;
    run_metrics.n_bytes = (uint64_t)(2 * (dim_M * dim_K * sizeof(TMul)
                                        + dim_N * dim_K * sizeof(TMul)
                                        + dim_M * dim_N * sizeof(TAcc)))
                         * NUM_LOOPS_BLAS;

    run_metrics.gflop_per_s = (double)(run_metrics.n_flops /
                              (run_metrics.time_ms * 0.001)) / 1.0e9;
    return run_metrics;
}

// ---------------------------------------------------------------------------
// Typed entry points
// ---------------------------------------------------------------------------

metrics onemkl_launch_fp32_fp32(uint64_t dim_M, uint64_t dim_N, uint64_t dim_K)
{
    return onemkl_launch<float, float>(dim_M, dim_N, dim_K);
}

metrics onemkl_launch_fp16_fp32(uint64_t dim_M, uint64_t dim_N, uint64_t dim_K)
{
    return onemkl_launch<sycl::half, float>(dim_M, dim_N, dim_K);
}

metrics onemkl_launch_bf16_fp32(uint64_t dim_M, uint64_t dim_N, uint64_t dim_K)
{
    return onemkl_launch<sycl::ext::oneapi::bfloat16, float>(dim_M, dim_N, dim_K);
}

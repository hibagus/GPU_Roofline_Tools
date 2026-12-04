#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <oneapi/mkl/blas.hpp>

#include <GPU_Roofline_Tools/launcher/oneapi/onemkl_launch.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/oneapi/syclcheck.sycl.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <GPU_Roofline_Tools/utils/common/global.h>

using bf16_t = sycl::ext::oneapi::bfloat16;

// Fill a device buffer with deterministic pseudo-random values: uniform in [-1, 1) for
// floating types, integers in [-8, 7] for int8. Uninitialized device memory can hold NaNs,
// denormals or zeros, which change both the timing and the power of a GEMM.
// GRT_BLAS_FILL=zero|ones overrides the random fill (to measure data-dependent power).
static int fill_mode()
{
    const char* e = std::getenv("GRT_BLAS_FILL");
    if (!e) return 0;
    std::string v(e);
    if (v == "zero") return 1;
    if (v == "ones") return 2;
    return 0;
}

template<typename T>
static void fill_random(sycl::queue& q, T* p, uint64_t n, uint32_t seed)
{
    const int mode = fill_mode();
    // Chunks of 2^30 elements: SYCL ranges must fit in int (GEMV at S >= 65536 has > 2^31 elements).
    const uint64_t chunk = 1ULL << 30;
    for (uint64_t off = 0; off < n; off += chunk) {
    const uint64_t len = std::min(chunk, n - off);
    q.parallel_for(sycl::range<1>(len), [=](sycl::id<1> id) {
        const uint64_t i = off + id[0];
        uint64_t x = i * 0x9E3779B97F4A7C15ULL + seed;
        x ^= x >> 33; x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33; x *= 0xC4CEB9FE1A85EC53ULL;
        x ^= x >> 33;
        if (mode == 1) { p[i] = static_cast<T>(0.0f); return; }
        if (mode == 2) { p[i] = static_cast<T>(1.0f); return; }
        if constexpr (std::is_same_v<T, std::int8_t>) {
            p[i] = static_cast<std::int8_t>(static_cast<int>(x & 0xF) - 8);
        } else {
            float v = static_cast<float>(x >> 40) * (2.0f / 16777216.0f) - 1.0f;
            p[i] = static_cast<T>(v);
        }
    });
    }
    q.wait();
}

// C[M x N] = alpha * A[M x K] * B[K x N] + beta * C, row-major, no transposes, alpha = 1, beta = 0.
// TAB: A/B element type, TC: C element type, TS: alpha/beta type, mode: oneMKL compute mode
// (standard, or float_to_tf32 for the tf32 combination).
// Runs at least `iters` timed calls and keeps going until the summed time reaches min_time_s,
// so that power-monitored runs last long enough for 1 s sampling.
template<typename TAB, typename TC, typename TS>
static metrics onemkl_launch(uint64_t dim_M, uint64_t dim_N, uint64_t dim_K,
                             oneapi::mkl::blas::compute_mode mode,
                             uint32_t iters, double min_time_s)
{
    sycl::queue& q = getSYCLQueue();

    TAB* dev_A = sycl::malloc_device<TAB>(dim_M * dim_K, q);
    TAB* dev_B = sycl::malloc_device<TAB>(dim_K * dim_N, q);
    TC*  dev_C = sycl::malloc_device<TC>(dim_M * dim_N, q);
    if (!dev_A || !dev_B || !dev_C) {
        std::cerr << "[ERR!] Device allocation failed for GEMM " << dim_M << "x" << dim_N << "x" << dim_K << "\n";
        exit(1);
    }
    fill_random(q, dev_A, dim_M * dim_K, 1u);
    fill_random(q, dev_B, dim_K * dim_N, 2u);
    q.memset(dev_C, 0, dim_M * dim_N * sizeof(TC)).wait();

    const TS alpha = static_cast<TS>(1.0f);
    const TS beta  = static_cast<TS>(0.0f);

    auto gemm = [&]() {
        oneapi::mkl::blas::row_major::gemm(
            q,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            (int64_t)dim_M, (int64_t)dim_N, (int64_t)dim_K,
            alpha, dev_A, (int64_t)dim_K,
                   dev_B, (int64_t)dim_N,
            beta,  dev_C, (int64_t)dim_N,
            mode).wait();
    };

    // Warm-up (kernel selection and JIT happen here, outside the timed region)
    gemm();

    // Timed iterations: per-call chrono around a synchronous call, summed (rocBLAS/hipBLASLt pattern).
    std::vector<double> t_ms;
    double gpu_elapsed_time_ms = 0.0;
    while (t_ms.size() < iters || gpu_elapsed_time_ms < min_time_s * 1000.0) {
        auto t0 = std::chrono::high_resolution_clock::now();
        gemm();
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        t_ms.push_back(ms);
        gpu_elapsed_time_ms += ms;
    }

    sycl::free(dev_A, q);
    sycl::free(dev_B, q);
    sycl::free(dev_C, q);

    const uint64_t n_done = t_ms.size();
    const double flop_per_call = 2.0 * (double)dim_M * (double)dim_K * (double)dim_N;
    std::vector<double> s = t_ms;
    std::sort(s.begin(), s.end());
    const double med = s[s.size() / 2];
    std::cout << "[INFO] per-call ms: min " << s.front() << " median " << med << " max " << s.back()
              << " | TFLOP/s at median " << flop_per_call / (med * 1e-3) / 1e12
              << " | calls " << n_done << "\n";

    metrics run_metrics;
    run_metrics.n_iter   = (uint32_t)n_done;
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

    // Same byte model as the ROCm launchers (A, B and C, each counted twice).
    run_metrics.n_flops = (uint64_t)(2 * dim_M * dim_K * dim_N) * n_done;
    run_metrics.n_bytes = (uint64_t)(2 * (dim_M * dim_K * sizeof(TAB)
                                        + dim_N * dim_K * sizeof(TAB)
                                        + dim_M * dim_N * sizeof(TC)))
                         * n_done;

    run_metrics.gflop_per_s = flop_per_call * (double)n_done / (run_metrics.time_ms * 0.001) / 1.0e9;
    return run_metrics;
}

// ---------------------------------------------------------------------------
// Dispatch on (mult, accum, scale), named as in the ROCm benchmark
// ---------------------------------------------------------------------------

static metrics onemkl_dispatch(const std::string& mult, const std::string& accum, const std::string& scale,
                               uint64_t dim_M, uint64_t dim_N, uint64_t dim_K,
                               uint32_t iters, double min_time_s)
{
    using oneapi::mkl::blas::compute_mode;
    const compute_mode std_mode = compute_mode::standard;   // ignore MKL_BLAS_COMPUTE_MODE from the environment
    const std::string combo = mult + "/" + accum + "/" + scale;

    if (combo == "fp64/fp64/fp64") return onemkl_launch<double, double, double>(dim_M, dim_N, dim_K, std_mode, iters, min_time_s);
    if (combo == "fp32/fp32/fp32") return onemkl_launch<float, float, float>(dim_M, dim_N, dim_K, std_mode, iters, min_time_s);
    // tf32 is forced: with float_to_tf32 alone oneMKL may silently run plain fp32 (it does on B70, oneMKL 2026.0).
    if (combo == "tf32/fp32/fp32") return onemkl_launch<float, float, float>(dim_M, dim_N, dim_K, compute_mode::float_to_tf32 | compute_mode::force_alternate, iters, min_time_s);
    if (combo == "fp16/fp32/fp32") return onemkl_launch<sycl::half, float, float>(dim_M, dim_N, dim_K, std_mode, iters, min_time_s);
    if (combo == "fp16/fp16/fp16") return onemkl_launch<sycl::half, sycl::half, sycl::half>(dim_M, dim_N, dim_K, std_mode, iters, min_time_s);
    if (combo == "bf16/fp32/fp32") return onemkl_launch<bf16_t, float, float>(dim_M, dim_N, dim_K, std_mode, iters, min_time_s);
    if (combo == "bf16/bf16/fp32") return onemkl_launch<bf16_t, bf16_t, float>(dim_M, dim_N, dim_K, std_mode, iters, min_time_s);
    // oneMKL's int8 GEMM takes float alpha/beta; int32 scale (the ROCm spelling) maps to it.
    if (combo == "int8/int32/int32" || combo == "int8/int32/fp32")
        return onemkl_launch<std::int8_t, std::int32_t, float>(dim_M, dim_N, dim_K, std_mode, iters, min_time_s);

    std::cerr << "[ERR!] M_BLAS combination " << combo << " is not available in oneMKL. Supported mult/accum/scale: "
                 "fp64/fp64/fp64, fp32/fp32/fp32, tf32/fp32/fp32, fp16/fp32/fp32, fp16/fp16/fp16, "
                 "bf16/fp32/fp32, bf16/bf16/fp32, int8/int32/int32.\n";
    exit(1);
}

metrics onemkl_launch_gemm(const std::string& mult, const std::string& accum, const std::string& scale,
                           uint64_t dim_M, uint64_t dim_N, uint64_t dim_K,
                           uint32_t iters, double min_time_s)
{
    try {
        return onemkl_dispatch(mult, accum, scale, dim_M, dim_N, dim_K, iters, min_time_s);
    } catch (const oneapi::mkl::exception& e) {
        std::cerr << "[ERR!] oneMKL: " << e.what() << "\n";
        exit(2);
    } catch (const sycl::exception& e) {
        std::cerr << "[ERR!] SYCL: " << e.what() << "\n";
        exit(2);
    }
}

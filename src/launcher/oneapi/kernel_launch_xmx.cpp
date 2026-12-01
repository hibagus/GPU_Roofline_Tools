#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include <GPU_Roofline_Tools/kernel/oneapi/xmx.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_launch_xmx.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/oneapi/syclcheck.sycl.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <GPU_Roofline_Tools/utils/common/global.h>

// Must be a literal for [[sycl::reqd_sub_group_size]].
#define INTEL_XE_SG_SIZE 16

template<typename TMat, typename TMem, typename TAcc, int XMX_M, int XMX_N, int XMX_K, int ILP>
static sycl::event launch_xmx(sycl::queue& q, sycl::nd_range<1> r, TMem* A, TMem* B, TAcc* C, uint32_t n_subgroup)
{
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(r, [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(INTEL_XE_SG_SIZE)]] {
            sycl_xmx<TMat, TMem, TAcc, XMX_M, XMX_N, XMX_K, ILP>(item, A, B, C, n_subgroup);
        });
    });
}

template<typename TMat, typename TMem, typename TAcc, int XMX_M, int XMX_N, int XMX_K>
static metrics kernel_launch_xmx_sycl(uint32_t n_subgroup, uint32_t n_workgroup, uint32_t dev_sg_sz, uint32_t ilp)
{
    sycl::queue& q = getSYCLQueue();

    const uint32_t wg_size    = n_subgroup * dev_sg_sz;
    const uint32_t problem_sz = wg_size * n_workgroup;
    const uint32_t n_sg_total = n_subgroup * n_workgroup;

    const size_t nA = (size_t)n_sg_total * XMX_M * XMX_K;
    const size_t nB = (size_t)n_sg_total * XMX_K * XMX_N;
    const size_t nC = (size_t)n_sg_total * ilp * XMX_M * XMX_N;
    TMem* dev_buf_A = nullptr;
    TMem* dev_buf_B = nullptr;
    TAcc* dev_buf_C = nullptr;
    syclErrchk(dev_buf_A = sycl::malloc_device<TMem>(nA, q));
    syclErrchk(dev_buf_B = sycl::malloc_device<TMem>(nB, q));
    syclErrchk(dev_buf_C = sycl::malloc_device<TAcc>(nC, q));
    // Small nonzero inputs (1 for INT8; 1/64 for floating point) so the products stay finite.
    const TMem init = std::is_integral<TMem>::value ? (TMem)1 : (TMem)(1.0f / 64.0f);
    syclErrchk(q.fill(dev_buf_A, init, nA).wait());
    syclErrchk(q.fill(dev_buf_B, init, nB).wait());

    sycl::nd_range<1> r{sycl::range<1>(problem_sz), sycl::range<1>(wg_size)};

    sycl::event ev;
    switch (ilp) {
    case 1: ev = launch_xmx<TMat, TMem, TAcc, XMX_M, XMX_N, XMX_K, 1>(q, r, dev_buf_A, dev_buf_B, dev_buf_C, n_subgroup); break;
    case 2: ev = launch_xmx<TMat, TMem, TAcc, XMX_M, XMX_N, XMX_K, 2>(q, r, dev_buf_A, dev_buf_B, dev_buf_C, n_subgroup); break;
    case 4: ev = launch_xmx<TMat, TMem, TAcc, XMX_M, XMX_N, XMX_K, 4>(q, r, dev_buf_A, dev_buf_B, dev_buf_C, n_subgroup); break;
    case 8: ev = launch_xmx<TMat, TMem, TAcc, XMX_M, XMX_N, XMX_K, 8>(q, r, dev_buf_A, dev_buf_B, dev_buf_C, n_subgroup); break;
    default: std::cerr << "[ERR!] XMX ILP must be 1, 2, 4 or 8.\n"; std::exit(1);
    }
    syclErrchk(q.wait());

    const uint64_t t_start = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t t_end   = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
    const double gpu_elapsed_time_ms = (double)(t_end - t_start) * 1.0e-6;

    syclErrchk(sycl::free(dev_buf_A, q));
    syclErrchk(sycl::free(dev_buf_B, q));
    syclErrchk(sycl::free(dev_buf_C, q));

    metrics run_metrics;
    run_metrics.n_iter   = NUM_LOOPS_WMMA;
    run_metrics.n_thread = problem_sz;
    run_metrics.n_wg     = n_workgroup;
    run_metrics.n_wf     = n_subgroup;
    run_metrics.wf_size  = dev_sg_sz;
    run_metrics.wg_size  = wg_size;
    run_metrics.time_ms  = gpu_elapsed_time_ms;
    run_metrics.avg_clock   = 0;
    run_metrics.max_clock   = 0;
    run_metrics.min_clock   = 0;
    run_metrics.stdev_clock = 0;

    // FLOPs (or integer ops): 2*M*N*K per tile product; NUM_LOOPS_WMMA products per sub-group (any ILP).
    run_metrics.n_flops = (uint64_t)(2 * XMX_M * XMX_K * XMX_N) * n_sg_total * NUM_LOOPS_WMMA;
    // Bytes: tiles loaded and stored once per launch
    run_metrics.n_bytes = (nA + nB) * sizeof(TMem) + nC * sizeof(TAcc);
    run_metrics.gflop_per_s = (double)run_metrics.n_flops / (run_metrics.time_ms * 1.0e-3) / 1.0e9;
    return run_metrics;
}

// ---------------------------------------------------------------------------
// Typed entry points (Xe2 XMX tile shapes)
// ---------------------------------------------------------------------------

metrics kernel_launch_xmx_sycl_f32_8x16x16_bf16(uint32_t n_subgroup, uint32_t n_workgroup, uint32_t dev_sg_sz, uint32_t ilp)
{
    using bf16 = sycl::ext::oneapi::bfloat16;
    return kernel_launch_xmx_sycl<bf16, bf16, float, 8, 16, 16>(n_subgroup, n_workgroup, dev_sg_sz, ilp);
}

metrics kernel_launch_xmx_sycl_f32_8x16x16_fp16(uint32_t n_subgroup, uint32_t n_workgroup, uint32_t dev_sg_sz, uint32_t ilp)
{
    return kernel_launch_xmx_sycl<sycl::half, sycl::half, float, 8, 16, 16>(n_subgroup, n_workgroup, dev_sg_sz, ilp);
}

metrics kernel_launch_xmx_sycl_f32_8x16x8_tf32(uint32_t n_subgroup, uint32_t n_workgroup, uint32_t dev_sg_sz, uint32_t ilp)
{
    return kernel_launch_xmx_sycl<sycljm::precision::tf32, float, float, 8, 16, 8>(n_subgroup, n_workgroup, dev_sg_sz, ilp);
}

metrics kernel_launch_xmx_sycl_i32_8x16x32_int8(uint32_t n_subgroup, uint32_t n_workgroup, uint32_t dev_sg_sz, uint32_t ilp)
{
    return kernel_launch_xmx_sycl<int8_t, int8_t, int32_t, 8, 16, 32>(n_subgroup, n_workgroup, dev_sg_sz, ilp);
}

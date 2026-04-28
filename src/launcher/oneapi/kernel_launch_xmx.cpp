#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdint>

#include <GPU_Roofline_Tools/kernel/oneapi/xmx.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_launch_xmx.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/oneapi/syclcheck.sycl.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <GPU_Roofline_Tools/utils/common/global.h>

// Must be a literal for [[sycl::reqd_sub_group_size]].
#define INTEL_B70_SG_SIZE 16

template<typename TMul, typename TAcc, int XMX_M, int XMX_N, int XMX_K>
static metrics kernel_launch_xmx_sycl(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz)
{
    sycl::queue& q = getSYCLQueue();

    uint32_t wg_size    = n_subgroup * dev_sg_sz;
    uint32_t problem_sz = wg_size * n_workgroup;
    uint32_t n_sg_total = n_subgroup * n_workgroup;

    TMul* dev_buf_A = nullptr;
    TMul* dev_buf_B = nullptr;
    TAcc* dev_buf_C = nullptr;

    syclErrchk(dev_buf_A = sycl::malloc_device<TMul>((size_t)n_sg_total * XMX_M * XMX_K, q));
    syclErrchk(dev_buf_B = sycl::malloc_device<TMul>((size_t)n_sg_total * XMX_K * XMX_N, q));
    syclErrchk(dev_buf_C = sycl::malloc_device<TAcc>((size_t)n_sg_total * XMX_M * XMX_N, q));

    sycl::nd_range<1> exec_range{sycl::range<1>(problem_sz), sycl::range<1>(wg_size)};

    sycl::event ev = q.submit([&](sycl::handler& h) {
        h.parallel_for(exec_range,
            [=](sycl::nd_item<1> item)
                [[sycl::reqd_sub_group_size(INTEL_B70_SG_SIZE)]] {
                sycl_xmx<TMul, TAcc, XMX_M, XMX_N, XMX_K>(
                    item, dev_buf_A, dev_buf_B, dev_buf_C, n_subgroup);
            });
    });

    syclErrchk(q.wait());

    uint64_t t_start = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    uint64_t t_end   = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
    double gpu_elapsed_time_ms = (double)(t_end - t_start) * 1.0e-6;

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

    // FLOPs: 2 * M * K * N per tile per iteration, across all sub-groups
    run_metrics.n_flops = (uint64_t)(2 * XMX_M * XMX_K * XMX_N) * n_sg_total * NUM_LOOPS_WMMA;
    // Bytes: unique tiles loaded once per launch (loads amortised over iterations)
    run_metrics.n_bytes = (uint64_t)(XMX_M * XMX_K * sizeof(TMul)
                                   + XMX_K * XMX_N * sizeof(TMul)
                                   + XMX_M * XMX_N * sizeof(TAcc)) * n_sg_total;

    run_metrics.gflop_per_s = (double)(run_metrics.n_flops /
                              (run_metrics.time_ms * 0.001)) / 1.0e9;
    return run_metrics;
}

// ---------------------------------------------------------------------------
// Typed entry points matching Xe2-HPG XMX supported configurations
// ---------------------------------------------------------------------------

metrics kernel_launch_xmx_sycl_f32_8x16x16_bf16(uint32_t n_subgroup,
                                                  uint32_t n_workgroup,
                                                  uint32_t dev_sg_sz)
{
    return kernel_launch_xmx_sycl<sycl::ext::oneapi::bfloat16, float, 8, 16, 16>(
        n_subgroup, n_workgroup, dev_sg_sz);
}

metrics kernel_launch_xmx_sycl_f32_8x16x16_fp16(uint32_t n_subgroup,
                                                  uint32_t n_workgroup,
                                                  uint32_t dev_sg_sz)
{
    return kernel_launch_xmx_sycl<sycl::half, float, 8, 16, 16>(
        n_subgroup, n_workgroup, dev_sg_sz);
}

metrics kernel_launch_xmx_sycl_f32_8x16x8_tf32(uint32_t n_subgroup,
                                                 uint32_t n_workgroup,
                                                 uint32_t dev_sg_sz)
{
    namespace sycljm = sycl::ext::oneapi::experimental::matrix;
    return kernel_launch_xmx_sycl<sycljm::tf32, float, 8, 16, 8>(
        n_subgroup, n_workgroup, dev_sg_sz);
}

metrics kernel_launch_xmx_sycl_i32_8x16x32_int8(uint32_t n_subgroup,
                                                  uint32_t n_workgroup,
                                                  uint32_t dev_sg_sz)
{
    return kernel_launch_xmx_sycl<int8_t, int32_t, 8, 16, 32>(
        n_subgroup, n_workgroup, dev_sg_sz);
}

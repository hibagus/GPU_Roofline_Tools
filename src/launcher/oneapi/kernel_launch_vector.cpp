#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cstdlib>
#include <iostream>

#include <GPU_Roofline_Tools/kernel/oneapi/add.sycl.h>
#include <GPU_Roofline_Tools/kernel/oneapi/mul.sycl.h>
#include <GPU_Roofline_Tools/kernel/oneapi/fma.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_launch_vector.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/oneapi/syclcheck.sycl.h>
#include <GPU_Roofline_Tools/utils/common/optype.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <GPU_Roofline_Tools/utils/common/global.h>

// Launch one vector kernel with ILP independent chains per work-item and sub-group size SG (16 or 32).
// Xe2 runs fp32/fp64 natively at SIMD16; fp16 needs SIMD32 (sub-group 32) to fill the 512-bit XVE.
template<typename TCompute, int ILP, int SG>
static sycl::event launch_vector(sycl::queue& q, sycl::nd_range<1> r, optype op,
                                 TCompute* A, TCompute* B, TCompute* C, TCompute s1, TCompute s2)
{
    return q.submit([&](sycl::handler& h) {
        switch (op) {
        case V_ADD1: h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] { sycl_add_v1<TCompute, ILP>(it, A, s1); }); break;
        case V_ADD2: h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] { sycl_add_v2<TCompute, ILP>(it, A, B); }); break;
        case V_MUL1: h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] { sycl_mul_v1<TCompute, ILP>(it, A, s1); }); break;
        case V_MUL2: h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] { sycl_mul_v2<TCompute, ILP>(it, A, B); }); break;
        case V_FMA1: h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] { sycl_fma_v1<TCompute, ILP>(it, A, s1, s2); }); break;
        case V_FMA2: h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] { sycl_fma_v2<TCompute, ILP>(it, A, s1, C); }); break;
        case V_FMA3: h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] { sycl_fma_v3<TCompute, ILP>(it, A, B, C); }); break;
        default: std::cerr << "[ERR!] Not a vector operation.\n"; std::exit(1);
        }
    });
}

template<typename TCompute>
static metrics kernel_launch_vector_sycl(uint32_t n_subgroup, uint32_t n_workgroup,
                                         uint32_t dev_sg_sz, optype op, uint32_t ilp)
{
    sycl::queue& q = getSYCLQueue();

    // Execution geometry
    const uint32_t wg_size      = n_subgroup * dev_sg_sz;   // work-items per work-group
    const uint32_t problem_size = wg_size * n_workgroup;    // total work-items

    // Operands. Buffers are filled (not left uninitialised) so every run computes on the same normal numbers:
    // A = 1, B = C = 0.5, scalars 0.5. FMA chains then converge to 1, MUL chains decay, ADD chains grow.
    const bool needB = (op == V_ADD2 || op == V_MUL2 || op == V_FMA3);
    const bool needC = (op == V_FMA2 || op == V_FMA3);
    TCompute* dev_buf_A = nullptr;
    TCompute* dev_buf_B = nullptr;
    TCompute* dev_buf_C = nullptr;
    syclErrchk(dev_buf_A = sycl::malloc_device<TCompute>(problem_size, q));
    syclErrchk(q.fill(dev_buf_A, (TCompute)1.0f, problem_size).wait());
    if (needB) {
        syclErrchk(dev_buf_B = sycl::malloc_device<TCompute>(problem_size, q));
        syclErrchk(q.fill(dev_buf_B, (TCompute)0.5f, problem_size).wait());
    }
    if (needC) {
        syclErrchk(dev_buf_C = sycl::malloc_device<TCompute>(problem_size, q));
        syclErrchk(q.fill(dev_buf_C, (TCompute)0.5f, problem_size).wait());
    }
    const TCompute s1 = (TCompute)0.5f;
    const TCompute s2 = (TCompute)0.5f;

    sycl::nd_range<1> r{sycl::range<1>(problem_size), sycl::range<1>(wg_size)};

    sycl::event ev;
    const uint32_t key = ilp * 100 + dev_sg_sz;
    switch (key) {
    case 116:  ev = launch_vector<TCompute, 1,  16>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 216:  ev = launch_vector<TCompute, 2,  16>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 416:  ev = launch_vector<TCompute, 4,  16>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 816:  ev = launch_vector<TCompute, 8,  16>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 1616: ev = launch_vector<TCompute, 16, 16>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 132:  ev = launch_vector<TCompute, 1,  32>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 232:  ev = launch_vector<TCompute, 2,  32>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 432:  ev = launch_vector<TCompute, 4,  32>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 832:  ev = launch_vector<TCompute, 8,  32>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    case 1632: ev = launch_vector<TCompute, 16, 32>(q, r, op, dev_buf_A, dev_buf_B, dev_buf_C, s1, s2); break;
    default: std::cerr << "[ERR!] ILP must be 1, 2, 4, 8 or 16 and the sub-group size 16 or 32.\n"; std::exit(1);
    }
    syclErrchk(q.wait());

    // Kernel time from SYCL event profiling (ns -> ms)
    const uint64_t t_start = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t t_end   = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
    const double gpu_elapsed_time_ms = (double)(t_end - t_start) * 1.0e-6;

    syclErrchk(sycl::free(dev_buf_A, q));
    if (dev_buf_B) { syclErrchk(sycl::free(dev_buf_B, q)); }
    if (dev_buf_C) { syclErrchk(sycl::free(dev_buf_C, q)); }

    // Metrics (n_wf / wf_size hold the sub-group count / sub-group size). Device clock counters are not
    // available on Xe2 through SYCL, so the clock columns stay 0.
    metrics run_metrics;
    run_metrics.n_iter   = NUM_LOOPS;
    run_metrics.n_thread = problem_size;
    run_metrics.n_wg     = n_workgroup;
    run_metrics.n_wf     = n_subgroup;
    run_metrics.wf_size  = dev_sg_sz;
    run_metrics.wg_size  = wg_size;
    run_metrics.time_ms  = gpu_elapsed_time_ms;
    run_metrics.avg_clock   = 0;
    run_metrics.max_clock   = 0;
    run_metrics.min_clock   = 0;
    run_metrics.stdev_clock = 0;

    const uint64_t flops_per_op = (op == V_FMA1 || op == V_FMA2 || op == V_FMA3) ? 2 : 1;
    const uint64_t loads        = 1 + (needB ? 1 : 0) + (needC ? 1 : 0);
    run_metrics.n_flops = flops_per_op * (uint64_t)problem_size * (uint64_t)NUM_LOOPS;
    run_metrics.n_bytes = loads * (uint64_t)problem_size * sizeof(TCompute);
    run_metrics.gflop_per_s = (double)run_metrics.n_flops / (run_metrics.time_ms * 1.0e-3) / 1.0e9;
    return run_metrics;
}

// ---------------------------------------------------------------------------
// Typed entry points
// ---------------------------------------------------------------------------

metrics kernel_launch_vector_sycl_bf16(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op, uint32_t ilp)
{
    return kernel_launch_vector_sycl<sycl::ext::oneapi::bfloat16>(n_subgroup, n_workgroup, dev_sg_sz, op, ilp);
}

metrics kernel_launch_vector_sycl_fp16(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op, uint32_t ilp)
{
    return kernel_launch_vector_sycl<sycl::half>(n_subgroup, n_workgroup, dev_sg_sz, op, ilp);
}

metrics kernel_launch_vector_sycl_fp32(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op, uint32_t ilp)
{
    return kernel_launch_vector_sycl<float>(n_subgroup, n_workgroup, dev_sg_sz, op, ilp);
}

metrics kernel_launch_vector_sycl_fp64(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op, uint32_t ilp)
{
    return kernel_launch_vector_sycl<double>(n_subgroup, n_workgroup, dev_sg_sz, op, ilp);
}

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <cmath>
#include <cstdlib>

#include <GPU_Roofline_Tools/kernel/oneapi/add.sycl.h>
#include <GPU_Roofline_Tools/kernel/oneapi/mul.sycl.h>
#include <GPU_Roofline_Tools/kernel/oneapi/fma.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_launch_vector.sycl.h>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/oneapi/syclcheck.sycl.h>
#include <GPU_Roofline_Tools/utils/common/optype.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <GPU_Roofline_Tools/utils/common/global.h>

// Xe2-HPG (ARC Pro B70): SIMD16 XVEs → sub-group size 16.
// This must be a literal for [[intel::reqd_sub_group_size]].
#define INTEL_B70_SG_SIZE 16

template<typename TCompute>
static metrics kernel_launch_vector_sycl(uint32_t n_subgroup, uint32_t n_workgroup,
                                         uint32_t dev_sg_sz, optype op)
{
    sycl::queue& q = getSYCLQueue();

    // Execution geometry
    uint32_t wg_size      = n_subgroup * dev_sg_sz;     // threads per work-group
    uint32_t problem_size = wg_size    * n_workgroup;   // total threads
    uint32_t n_sg_total   = n_subgroup * n_workgroup;   // total sub-groups

    // Device memory
    TCompute* dev_buf_A = nullptr;
    TCompute* dev_buf_B = nullptr;
    TCompute* dev_buf_C = nullptr;
    uint64_t* dev_n_clockCount = nullptr;

    // Host memory for clock data
    uint64_t* n_clockCount = (uint64_t*)malloc(n_sg_total * sizeof(uint64_t));

    syclErrchk(dev_n_clockCount = sycl::malloc_device<uint64_t>(n_sg_total, q));

    if (op == V_MUL1 || op == V_FMA1 || op == V_ADD1) {
        syclErrchk(dev_buf_A = sycl::malloc_device<TCompute>(problem_size, q));
    } else if (op == V_ADD2 || op == V_MUL2 || op == V_FMA2) {
        syclErrchk(dev_buf_A = sycl::malloc_device<TCompute>(problem_size, q));
        syclErrchk(dev_buf_B = sycl::malloc_device<TCompute>(problem_size, q));
    } else if (op == V_FMA3) {
        syclErrchk(dev_buf_A = sycl::malloc_device<TCompute>(problem_size, q));
        syclErrchk(dev_buf_B = sycl::malloc_device<TCompute>(problem_size, q));
        syclErrchk(dev_buf_C = sycl::malloc_device<TCompute>(problem_size, q));
    }

    const TCompute constant1 = static_cast<TCompute>(0.0f);
    const TCompute constant2 = static_cast<TCompute>(0.0f);

    sycl::nd_range<1> exec_range(sycl::range<1>(problem_size),
                                 sycl::range<1>(wg_size));

    // Dispatch kernel based on operation type.
    // [[intel::reqd_sub_group_size(16)]] forces Xe2 SIMD16 execution.
    sycl::event ev;

    if (op == V_ADD1) {
        ev = q.submit([&](sycl::handler& h) {
            TCompute B = constant1;
            h.parallel_for(exec_range,
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(INTEL_B70_SG_SIZE)]] {
                    sycl_add_v1(item, dev_buf_A, B, dev_n_clockCount, n_subgroup);
                });
        });
    } else if (op == V_ADD2) {
        ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(exec_range,
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(INTEL_B70_SG_SIZE)]] {
                    sycl_add_v2(item, dev_buf_A, dev_buf_B, dev_n_clockCount, n_subgroup);
                });
        });
    } else if (op == V_MUL1) {
        ev = q.submit([&](sycl::handler& h) {
            TCompute B = constant1;
            h.parallel_for(exec_range,
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(INTEL_B70_SG_SIZE)]] {
                    sycl_mul_v1(item, dev_buf_A, B, dev_n_clockCount, n_subgroup);
                });
        });
    } else if (op == V_MUL2) {
        ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(exec_range,
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(INTEL_B70_SG_SIZE)]] {
                    sycl_mul_v2(item, dev_buf_A, dev_buf_B, dev_n_clockCount, n_subgroup);
                });
        });
    } else if (op == V_FMA1) {
        ev = q.submit([&](sycl::handler& h) {
            TCompute B = constant1;
            TCompute C = constant2;
            h.parallel_for(exec_range,
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(INTEL_B70_SG_SIZE)]] {
                    sycl_fma_v1(item, dev_buf_A, B, C, dev_n_clockCount, n_subgroup);
                });
        });
    } else if (op == V_FMA2) {
        ev = q.submit([&](sycl::handler& h) {
            TCompute B = constant1;
            h.parallel_for(exec_range,
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(INTEL_B70_SG_SIZE)]] {
                    sycl_fma_v2(item, dev_buf_A, B, dev_buf_C, dev_n_clockCount, n_subgroup);
                });
        });
    } else if (op == V_FMA3) {
        ev = q.submit([&](sycl::handler& h) {
            h.parallel_for(exec_range,
                [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(INTEL_B70_SG_SIZE)]] {
                    sycl_fma_v3(item, dev_buf_A, dev_buf_B, dev_buf_C,
                                dev_n_clockCount, n_subgroup);
                });
        });
    }

    syclErrchk(q.wait());

    // Wall-clock time from SYCL event profiling (nanoseconds → milliseconds)
    uint64_t t_start = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    uint64_t t_end   = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
    double gpu_elapsed_time_ms = (double)(t_end - t_start) * 1.0e-6;

    // Copy per-sub-group clock counts to host
    syclErrchk(q.memcpy(n_clockCount, dev_n_clockCount,
                        n_sg_total * sizeof(uint64_t)).wait());

    // Compute clock statistics (avg, min, max, stdev)
    double   average_clock = 0.0;
    uint64_t max_clock     = n_clockCount[0];
    uint64_t min_clock     = n_clockCount[0];
    uint64_t sum_clock     = 0;

    for (uint32_t i = 0; i < n_sg_total; i++) {
        sum_clock += n_clockCount[i];
        if (n_clockCount[i] < min_clock) min_clock = n_clockCount[i];
        if (n_clockCount[i] > max_clock) max_clock = n_clockCount[i];
    }
    average_clock = (double)sum_clock / n_sg_total;

    double square_sum_clock = 0.0;
    for (uint32_t i = 0; i < n_sg_total; i++) {
        double diff = (double)n_clockCount[i] - average_clock;
        square_sum_clock += diff * diff;
    }
    double stdev_clock = sqrt(square_sum_clock / n_sg_total);

    // Free device memory
    syclErrchk(sycl::free(dev_n_clockCount, q));
    syclErrchk(sycl::free(dev_buf_A, q));
    if (dev_buf_B) { syclErrchk(sycl::free(dev_buf_B, q)); }
    if (dev_buf_C) { syclErrchk(sycl::free(dev_buf_C, q)); }
    free(n_clockCount);

    // Fill metrics (n_wf / wf_size reused for sub-group count / sub-group size)
    metrics run_metrics;
    run_metrics.n_iter   = NUM_LOOPS;
    run_metrics.n_thread = problem_size;
    run_metrics.n_wg     = n_workgroup;
    run_metrics.n_wf     = n_subgroup;
    run_metrics.wf_size  = dev_sg_sz;
    run_metrics.wg_size  = wg_size;
    run_metrics.time_ms  = gpu_elapsed_time_ms;

    run_metrics.avg_clock   = average_clock;
    run_metrics.max_clock   = max_clock;
    run_metrics.min_clock   = min_clock;
    run_metrics.stdev_clock = stdev_clock;

    if      (op == V_ADD1) { run_metrics.n_flops=(uint64_t)1*problem_size*NUM_LOOPS; run_metrics.n_bytes=(uint64_t)1*problem_size*sizeof(TCompute); }
    else if (op == V_ADD2) { run_metrics.n_flops=(uint64_t)1*problem_size*NUM_LOOPS; run_metrics.n_bytes=(uint64_t)2*problem_size*sizeof(TCompute); }
    else if (op == V_MUL1) { run_metrics.n_flops=(uint64_t)1*problem_size*NUM_LOOPS; run_metrics.n_bytes=(uint64_t)1*problem_size*sizeof(TCompute); }
    else if (op == V_MUL2) { run_metrics.n_flops=(uint64_t)1*problem_size*NUM_LOOPS; run_metrics.n_bytes=(uint64_t)2*problem_size*sizeof(TCompute); }
    else if (op == V_FMA1) { run_metrics.n_flops=(uint64_t)2*problem_size*NUM_LOOPS; run_metrics.n_bytes=(uint64_t)1*problem_size*sizeof(TCompute); }
    else if (op == V_FMA2) { run_metrics.n_flops=(uint64_t)2*problem_size*NUM_LOOPS; run_metrics.n_bytes=(uint64_t)2*problem_size*sizeof(TCompute); }
    else if (op == V_FMA3) { run_metrics.n_flops=(uint64_t)2*problem_size*NUM_LOOPS; run_metrics.n_bytes=(uint64_t)3*problem_size*sizeof(TCompute); }

    run_metrics.gflop_per_s = (double)(run_metrics.n_flops /
                              (run_metrics.time_ms * 0.001)) / 1000000000.0;
    return run_metrics;
}

// ---------------------------------------------------------------------------
// Typed entry points
// ---------------------------------------------------------------------------

metrics kernel_launch_vector_sycl_bf16(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op)
{
    return kernel_launch_vector_sycl<sycl::ext::oneapi::bfloat16>(
        n_subgroup, n_workgroup, dev_sg_sz, op);
}

metrics kernel_launch_vector_sycl_fp16(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op)
{
    return kernel_launch_vector_sycl<sycl::half>(
        n_subgroup, n_workgroup, dev_sg_sz, op);
}

metrics kernel_launch_vector_sycl_fp32(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op)
{
    return kernel_launch_vector_sycl<float>(
        n_subgroup, n_workgroup, dev_sg_sz, op);
}

metrics kernel_launch_vector_sycl_fp64(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op)
{
    return kernel_launch_vector_sycl<double>(
        n_subgroup, n_workgroup, dev_sg_sz, op);
}

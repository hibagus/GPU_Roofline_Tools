#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <GPU_Roofline_Tools/utils/common/global.h>

namespace sycl_clock = sycl::ext::oneapi::experimental;

// V_FMA3: a = a*b + c  (3 buffer loads)
template<typename TCompute>
inline void sycl_fma_v3(sycl::nd_item<1> item,
                        TCompute* buf_A, TCompute* buf_B, TCompute* buf_C,
                        uint64_t* dev_n_clockCount, uint32_t n_sg_per_wg)
{
    auto     sg       = item.get_sub_group();
    uint32_t wg_id    = (uint32_t)item.get_group(0);
    uint32_t sg_in_wg = (uint32_t)sg.get_group_id();
    uint32_t sg_id    = wg_id * n_sg_per_wg + sg_in_wg;
    uint32_t lane_id  = (uint32_t)sg.get_local_id();
    uint32_t gid      = (uint32_t)item.get_global_id(0);

    TCompute a = buf_A[gid];
    TCompute b = buf_B[gid];
    TCompute c = buf_C[gid];

    // uint64_t start_time = sycl_clock::clock<sycl_clock::clock_scope::device>();
    #pragma unroll
    for (int iter = 0; iter < NUM_LOOPS; iter++)
        a = a * b + c;
    // uint64_t end_time = sycl_clock::clock<sycl_clock::clock_scope::device>();

    buf_A[gid] = a;
    // if (lane_id == 0) dev_n_clockCount[sg_id] = end_time - start_time;
}

// V_FMA2: a = a*B + c  (scalar B, 2 buffer loads)
template<typename TCompute>
inline void sycl_fma_v2(sycl::nd_item<1> item,
                        TCompute* buf_A, TCompute B, TCompute* buf_C,
                        uint64_t* dev_n_clockCount, uint32_t n_sg_per_wg)
{
    auto     sg       = item.get_sub_group();
    uint32_t wg_id    = (uint32_t)item.get_group(0);
    uint32_t sg_in_wg = (uint32_t)sg.get_group_id();
    uint32_t sg_id    = wg_id * n_sg_per_wg + sg_in_wg;
    uint32_t lane_id  = (uint32_t)sg.get_local_id();
    uint32_t gid      = (uint32_t)item.get_global_id(0);

    TCompute a = buf_A[gid];
    TCompute c = buf_C[gid];

    // uint64_t start_time = sycl_clock::clock<sycl_clock::clock_scope::device>();
    #pragma unroll
    for (int iter = 0; iter < NUM_LOOPS; iter++)
        a = a * B + c;
    // uint64_t end_time = sycl_clock::clock<sycl_clock::clock_scope::device>();

    buf_A[gid] = a;
    // if (lane_id == 0) dev_n_clockCount[sg_id] = end_time - start_time;
}

// V_FMA1: a = a*B + C  (2 scalar constants, 1 buffer load)
template<typename TCompute>
inline void sycl_fma_v1(sycl::nd_item<1> item,
                        TCompute* buf_A, TCompute B, TCompute C,
                        uint64_t* dev_n_clockCount, uint32_t n_sg_per_wg)
{
    auto     sg       = item.get_sub_group();
    uint32_t wg_id    = (uint32_t)item.get_group(0);
    uint32_t sg_in_wg = (uint32_t)sg.get_group_id();
    uint32_t sg_id    = wg_id * n_sg_per_wg + sg_in_wg;
    uint32_t lane_id  = (uint32_t)sg.get_local_id();
    uint32_t gid      = (uint32_t)item.get_global_id(0);

    TCompute a = buf_A[gid];

    // uint64_t start_time = sycl_clock::clock<sycl_clock::clock_scope::device>();
    #pragma unroll
    for (int iter = 0; iter < NUM_LOOPS; iter++)
        a = a * B + C;
    // uint64_t end_time = sycl_clock::clock<sycl_clock::clock_scope::device>();

    buf_A[gid] = a;
    // if (lane_id == 0) dev_n_clockCount[sg_id] = end_time - start_time;
}

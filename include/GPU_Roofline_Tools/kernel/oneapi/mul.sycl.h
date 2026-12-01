#pragma once
#include <sycl/sycl.hpp>
#include <GPU_Roofline_Tools/utils/common/global.h>

// Vector multiply kernels for Intel Xe GPUs.
// Each work-item runs ILP independent dependency chains (ILP = 1 is the CDNA3-paper kernel: one chain, latency
// exposed). Every work-item does NUM_LOOPS operations in total, split evenly over the ILP chains, so the op count
// does not depend on ILP. The chains start from different values, so the compiler cannot merge them.

// V_MUL1: a = a * B  (scalar B, 1 buffer load)
template<typename TCompute, int ILP>
inline void sycl_mul_v1(sycl::nd_item<1> item, TCompute* buf_A, TCompute B)
{
    const uint32_t gid = (uint32_t)item.get_global_id(0);
    const TCompute a0 = buf_A[gid];
    TCompute a[ILP];
    #pragma unroll
    for (int k = 0; k < ILP; k++) a[k] = a0 + (TCompute)(float)k;

    #pragma unroll 4
    for (uint32_t iter = 0; iter < (uint32_t)(NUM_LOOPS / ILP); iter++) {
        #pragma unroll
        for (int k = 0; k < ILP; k++) a[k] = a[k] * B;
    }

    TCompute s = a[0];
    #pragma unroll
    for (int k = 1; k < ILP; k++) s = s + a[k];
    buf_A[gid] = s;
}

// V_MUL2: a = a * b  (2 buffer loads)
template<typename TCompute, int ILP>
inline void sycl_mul_v2(sycl::nd_item<1> item, TCompute* buf_A, const TCompute* buf_B)
{
    const uint32_t gid = (uint32_t)item.get_global_id(0);
    const TCompute a0 = buf_A[gid];
    const TCompute b = buf_B[gid];
    TCompute a[ILP];
    #pragma unroll
    for (int k = 0; k < ILP; k++) a[k] = a0 + (TCompute)(float)k;

    #pragma unroll 4
    for (uint32_t iter = 0; iter < (uint32_t)(NUM_LOOPS / ILP); iter++) {
        #pragma unroll
        for (int k = 0; k < ILP; k++) a[k] = a[k] * b;
    }

    TCompute s = a[0];
    #pragma unroll
    for (int k = 1; k < ILP; k++) s = s + a[k];
    buf_A[gid] = s;
}

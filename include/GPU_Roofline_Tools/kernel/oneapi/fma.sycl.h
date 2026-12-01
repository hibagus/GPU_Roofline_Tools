#pragma once
#include <sycl/sycl.hpp>
#include <GPU_Roofline_Tools/utils/common/global.h>

// Vector fused multiply-add kernels for Intel Xe GPUs.
// Each work-item runs ILP independent dependency chains (ILP = 1 is the CDNA3-paper kernel: one chain, latency
// exposed). Every work-item does NUM_LOOPS operations in total, split evenly over the ILP chains, so the op count
// does not depend on ILP. The chains start from different values, so the compiler cannot merge them.
//
// The FMA is written as sycl::fma for fp64/fp32/fp16, so it stays one fused instruction under -fp-model=precise
// (which the build uses, so the compiler cannot reassociate the chains). bfloat16 has no sycl::fma; SYCL does its
// arithmetic in float, so a*b + c is used there.
template<typename T>
inline T xe_fma(T a, T b, T c)
{
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float> || std::is_same_v<T, sycl::half>)
        return sycl::fma(a, b, c);
    else
        return a * b + c;
}

// V_FMA3: a = a*b + c  (3 buffer loads)
template<typename TCompute, int ILP>
inline void sycl_fma_v3(sycl::nd_item<1> item, TCompute* buf_A, const TCompute* buf_B, const TCompute* buf_C)
{
    const uint32_t gid = (uint32_t)item.get_global_id(0);
    const TCompute a0 = buf_A[gid];
    const TCompute b = buf_B[gid];
    const TCompute c = buf_C[gid];
    TCompute a[ILP];
    #pragma unroll
    for (int k = 0; k < ILP; k++) a[k] = a0 + (TCompute)(float)k;

    #pragma unroll 4
    for (uint32_t iter = 0; iter < (uint32_t)(NUM_LOOPS / ILP); iter++) {
        #pragma unroll
        for (int k = 0; k < ILP; k++) a[k] = xe_fma(a[k], b, c);
    }

    TCompute s = a[0];
    #pragma unroll
    for (int k = 1; k < ILP; k++) s = s + a[k];
    buf_A[gid] = s;
}

// V_FMA2: a = a*B + c  (scalar B, 2 buffer loads)
template<typename TCompute, int ILP>
inline void sycl_fma_v2(sycl::nd_item<1> item, TCompute* buf_A, TCompute B, const TCompute* buf_C)
{
    const uint32_t gid = (uint32_t)item.get_global_id(0);
    const TCompute a0 = buf_A[gid];
    const TCompute c = buf_C[gid];
    TCompute a[ILP];
    #pragma unroll
    for (int k = 0; k < ILP; k++) a[k] = a0 + (TCompute)(float)k;

    #pragma unroll 4
    for (uint32_t iter = 0; iter < (uint32_t)(NUM_LOOPS / ILP); iter++) {
        #pragma unroll
        for (int k = 0; k < ILP; k++) a[k] = xe_fma(a[k], B, c);
    }

    TCompute s = a[0];
    #pragma unroll
    for (int k = 1; k < ILP; k++) s = s + a[k];
    buf_A[gid] = s;
}

// V_FMA1: a = a*B + C  (scalars B and C, 1 buffer load)
template<typename TCompute, int ILP>
inline void sycl_fma_v1(sycl::nd_item<1> item, TCompute* buf_A, TCompute B, TCompute C)
{
    const uint32_t gid = (uint32_t)item.get_global_id(0);
    const TCompute a0 = buf_A[gid];
    TCompute a[ILP];
    #pragma unroll
    for (int k = 0; k < ILP; k++) a[k] = a0 + (TCompute)(float)k;

    #pragma unroll 4
    for (uint32_t iter = 0; iter < (uint32_t)(NUM_LOOPS / ILP); iter++) {
        #pragma unroll
        for (int k = 0; k < ILP; k++) a[k] = xe_fma(a[k], B, C);
    }

    TCompute s = a[0];
    #pragma unroll
    for (int k = 1; k < ILP; k++) s = s + a[k];
    buf_A[gid] = s;
}

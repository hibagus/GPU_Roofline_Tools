#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <GPU_Roofline_Tools/utils/common/global.h>

namespace sycljm = sycl::ext::oneapi::experimental::matrix;

// XMX (DPAS) peak kernel: each sub-group keeps ILP independent XMX_M x XMX_N accumulator tiles and multiplies
// the same A (XMX_M x XMX_K) and B (XMX_K x XMX_N) tiles into each of them. ILP = 1 is one dependent chain
// (latency exposed, the CDNA3-paper WMMA kernel). Each sub-group does NUM_LOOPS_WMMA tile products in total,
// split evenly over the ILP accumulators, so the FLOP count does not depend on ILP.
//
// Xe2 (Arc Pro B70) tile shapes, sub-group size 16:
//   BF16 / FP16 -> FP32 : 8 x 16 x 16
//   TF32        -> FP32 : 8 x 16 x 8   (TMat = precision::tf32, stored as float)
//   INT8        -> INT32: 8 x 16 x 32
//
// TMat is the joint_matrix element type, TMem the type in memory (they differ only for TF32).
// Layout: A row_major M x K (stride K), B row_major K x N (stride N), C: ILP row_major M x N tiles (stride N).
template<typename TMat, typename TMem, typename TAcc, int XMX_M, int XMX_N, int XMX_K, int ILP>
inline void sycl_xmx(sycl::nd_item<1> item, TMem* buf_A, TMem* buf_B, TAcc* buf_C, uint32_t n_sg_per_wg)
{
    auto     sg       = item.get_sub_group();
    uint32_t sg_id    = (uint32_t)item.get_group(0) * n_sg_per_wg + (uint32_t)sg.get_group_id();

    auto pA = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                  buf_A + (size_t)sg_id * XMX_M * XMX_K);
    auto pB = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                  buf_B + (size_t)sg_id * XMX_K * XMX_N);
    auto pC = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                  buf_C + (size_t)sg_id * ILP * XMX_M * XMX_N);

    sycljm::joint_matrix<sycl::sub_group, TMat, sycljm::use::a, XMX_M, XMX_K, sycljm::layout::row_major> mat_a;
    sycljm::joint_matrix<sycl::sub_group, TMat, sycljm::use::b, XMX_K, XMX_N, sycljm::layout::row_major> mat_b;
    sycljm::joint_matrix<sycl::sub_group, TAcc, sycljm::use::accumulator, XMX_M, XMX_N> mat_c[ILP];

    sycljm::joint_matrix_load(sg, mat_a, pA, XMX_K);
    sycljm::joint_matrix_load(sg, mat_b, pB, XMX_N);
    #pragma unroll
    for (int k = 0; k < ILP; k++) sycljm::joint_matrix_fill(sg, mat_c[k], static_cast<TAcc>(k));

    for (uint32_t iter = 0; iter < (uint32_t)(NUM_LOOPS_WMMA / ILP); iter++) {
        #pragma unroll
        for (int k = 0; k < ILP; k++) sycljm::joint_matrix_mad(sg, mat_c[k], mat_a, mat_b, mat_c[k]);
    }

    // Store every accumulator (buf_C holds ILP tiles per sub-group), so no chain is dead code.
    #pragma unroll
    for (int k = 0; k < ILP; k++)
        sycljm::joint_matrix_store(sg, mat_c[k], pC + (size_t)k * XMX_M * XMX_N, XMX_N, sycljm::layout::row_major);
}

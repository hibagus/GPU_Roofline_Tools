#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <GPU_Roofline_Tools/utils/common/global.h>

namespace sycl_clock = sycl::ext::oneapi::experimental;
namespace sycljm    = sycl::ext::oneapi::experimental::matrix;

// XMX tile kernel: each sub-group performs XMX_M×XMX_N×XMX_K multiply-accumulate.
//
// Xe2-HPG (ARC Pro B70) supported tile shapes (sub-group size 16):
//   BF16→FP32 : XMX_M=8, XMX_N=16, XMX_K=16
//   FP16→FP32 : XMX_M=8, XMX_N=16, XMX_K=16
//   TF32→FP32 : XMX_M=8, XMX_N=16, XMX_K=8
//   INT8→INT32: XMX_M=8, XMX_N=16, XMX_K=32
//
// Memory layout:
//   A — row_major M×K, stride = K
//   B — col_major K×N, stride = K  (i.e., physically N×K row-major)
//   C — row_major M×N, stride = N
template<typename TMul, typename TAcc, int XMX_M, int XMX_N, int XMX_K>
inline void sycl_xmx(sycl::nd_item<1> item,
                     TMul* buf_A, TMul* buf_B, TAcc* buf_C,
                     uint32_t n_sg_per_wg)
{
    auto     sg       = item.get_sub_group();
    uint32_t wg_id    = (uint32_t)item.get_group(0);
    uint32_t sg_in_wg = (uint32_t)sg.get_group_id();
    uint32_t sg_id    = wg_id * n_sg_per_wg + sg_in_wg;

    // Each sub-group owns its own tile slice in the flat USM allocation.
    TMul const* local_A = buf_A + (size_t)sg_id * XMX_M * XMX_K;
    TMul const* local_B = buf_B + (size_t)sg_id * XMX_K * XMX_N;
    TAcc*       local_C = buf_C + (size_t)sg_id * XMX_M * XMX_N;

    sycljm::joint_matrix<sycl::sub_group, TMul, sycljm::use::a,
                         XMX_M, XMX_K, sycljm::layout::row_major> mat_a;
    sycljm::joint_matrix<sycl::sub_group, TMul, sycljm::use::b,
                         XMX_K, XMX_N, sycljm::layout::col_major> mat_b;
    sycljm::joint_matrix<sycl::sub_group, TAcc, sycljm::use::accumulator,
                         XMX_M, XMX_N>                             mat_c;

    // Load A (row_major, stride=K) and B (col_major, stride=K).
    sycljm::joint_matrix_load(sg, mat_a, local_A, XMX_K);
    sycljm::joint_matrix_load(sg, mat_b, local_B, XMX_K);
    sycljm::joint_matrix_fill(sg, mat_c, static_cast<TAcc>(0));

    for (int iter = 0; iter < NUM_LOOPS_WMMA; iter++)
        mat_c = sycljm::joint_matrix_mad(sg, mat_a, mat_b, mat_c);

    sycljm::joint_matrix_store(sg, mat_c, local_C, XMX_N,
                               sycljm::layout::row_major);
}

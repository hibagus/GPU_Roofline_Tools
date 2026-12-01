#pragma once
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <cstdint>

// Xe2-HPG XMX entry points — one per supported tile/precision combination.
// n_subgroup : sub-groups per work-group
// n_workgroup: work-groups in the NDRange
// dev_sg_sz  : sub-group size (16 for ARC Pro B70)
// ilp        : independent accumulator tiles per sub-group (1, 2, 4, 8); 1 = CDNA3-paper kernel

// BF16 multiply, FP32 accumulate — 8×16×16 tile
metrics kernel_launch_xmx_sycl_f32_8x16x16_bf16(uint32_t n_subgroup,
                                                  uint32_t n_workgroup,
                                                  uint32_t dev_sg_sz, uint32_t ilp);

// FP16 multiply, FP32 accumulate — 8×16×16 tile
metrics kernel_launch_xmx_sycl_f32_8x16x16_fp16(uint32_t n_subgroup,
                                                  uint32_t n_workgroup,
                                                  uint32_t dev_sg_sz, uint32_t ilp);

// TF32 multiply, FP32 accumulate — 8×16×8 tile
metrics kernel_launch_xmx_sycl_f32_8x16x8_tf32(uint32_t n_subgroup,
                                                 uint32_t n_workgroup,
                                                 uint32_t dev_sg_sz, uint32_t ilp);

// INT8 multiply, INT32 accumulate — 8×16×32 tile
metrics kernel_launch_xmx_sycl_i32_8x16x32_int8(uint32_t n_subgroup,
                                                  uint32_t n_workgroup,
                                                  uint32_t dev_sg_sz, uint32_t ilp);

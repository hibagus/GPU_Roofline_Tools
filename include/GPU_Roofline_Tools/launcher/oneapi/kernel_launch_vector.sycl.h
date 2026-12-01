#pragma once
#include <GPU_Roofline_Tools/utils/common/optype.h>
#include <GPU_Roofline_Tools/utils/common/metrics.h>
#include <cstdint>

// Typed entry points (mirror AMD kernel_launch_vector.hip.h naming).
// n_subgroup : number of sub-groups (wavefront equivalent) per work-group
// n_workgroup: number of work-groups (blocks) in the NDRange
// dev_sg_sz  : sub-group size (16 for Intel ARC Pro B70 Xe2-HPG)
// ilp        : independent dependency chains per work-item (1, 2, 4, 8, 16); 1 = CDNA3-paper kernel
metrics kernel_launch_vector_sycl_bf16(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op, uint32_t ilp);
metrics kernel_launch_vector_sycl_fp16(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op, uint32_t ilp);
metrics kernel_launch_vector_sycl_fp32(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op, uint32_t ilp);
metrics kernel_launch_vector_sycl_fp64(uint32_t n_subgroup, uint32_t n_workgroup,
                                       uint32_t dev_sg_sz, optype op, uint32_t ilp);

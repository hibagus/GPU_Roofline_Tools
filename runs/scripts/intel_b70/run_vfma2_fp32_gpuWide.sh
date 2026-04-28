#!/bin/bash

../../../bin/intel_b70_bench \
    --device 0 \
    --operations V_FMA2 \
    --vector-data-type fp32 \
    --min-subgroup 16 \
    --max-subgroup 16 \
    --step-subgroup 1 \
    --min-workgroup 1 \
    --max-workgroup 256 \
    --step-workgroup 1 \
    2>&1 | tee ../../outputs/intel_b70/run_vfma2_fp32_gpuWide.out

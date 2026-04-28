#!/bin/bash

../../../bin/intel_b70_bench \
    --device 0 \
    --operations V_ADD1 \
    --vector-data-type fp16 \
    --min-subgroup 16 \
    --max-subgroup 16 \
    --step-subgroup 1 \
    --min-workgroup 1 \
    --max-workgroup 256 \
    --step-workgroup 1 \
    2>&1 | tee ../../outputs/intel_b70/run_vadd1_fp16_gpuWide.out

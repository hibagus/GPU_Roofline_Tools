#!/bin/bash

../../../bin/intel_b70_bench \
    --device 0 \
    --operations M_WMMA \
    --matrix-mult-type tf32 \
    --min-subgroup 16 \
    --max-subgroup 16 \
    --step-subgroup 1 \
    --min-workgroup 1 \
    --max-workgroup 256 \
    --step-workgroup 1 \
    2>&1 | tee ../../outputs/intel_b70/run_xmx_tf32_gpuWide.out

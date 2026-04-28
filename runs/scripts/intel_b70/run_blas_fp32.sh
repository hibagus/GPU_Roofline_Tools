#!/bin/bash

../../../bin/intel_b70_bench \
    --device 0 \
    --operations M_BLAS \
    --matrix-mult-type fp32 \
    --dim-M 4096 \
    --dim-K 4096 \
    --dim-N 4096 \
    2>&1 | tee ../../outputs/intel_b70/run_blas_fp32.out

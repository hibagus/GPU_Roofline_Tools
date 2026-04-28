#!/bin/bash

../../../bin/intel_b70_bench \
    --device 0 \
    --operations M_BLAS \
    --matrix-mult-type bf16 \
    --dim-M 4096 \
    --dim-K 4096 \
    --dim-N 4096 \
    2>&1 | tee ../../outputs/intel_b70/run_blas_bf16.out

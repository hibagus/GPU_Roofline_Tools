#!/bin/bash
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:*}
mkdir -p ../outputs

../../../bin/intel_b70_bench \
    --device ${DEVICE:-0} \
    --operations M_BLAS \
    --matrix-mult-type fp32 \
    --dim-M 4096 \
    --dim-K 4096 \
    --dim-N 4096 \
    2>&1 | tee ../outputs/run_blas_fp32.out

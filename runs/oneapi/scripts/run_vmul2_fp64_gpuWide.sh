#!/bin/bash
# ILP (default 1) = independent chains; DEVICE (default 0) = GPU index among Level Zero devices.
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:*}
mkdir -p ../outputs

../../../bin/intel_b70_bench \
    --device ${DEVICE:-0} \
    --ilp ${ILP:-1} \
    --operations V_MUL2 \
    --vector-data-type fp64 \
    --min-subgroup 16 \
    --max-subgroup 16 \
    --step-subgroup 1 \
    --min-workgroup 1 \
    --max-workgroup 256 \
    --step-workgroup 1 \
    2>&1 | tee ../outputs/run_vmul2_fp64_gpuWide_ilp${ILP:-1}.out

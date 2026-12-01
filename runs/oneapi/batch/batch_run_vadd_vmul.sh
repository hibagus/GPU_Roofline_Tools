#!/bin/bash
# Batch run: V_ADD and V_MUL vector operations, all precisions, GPU-wide sweep
# Intel ARC Pro B70 (Xe2-HPG)

export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:*}
mkdir -p ../outputs

BIN=../../../bin/intel_b70_bench
DEVICE=${DEVICE:-0}
# ILP 1 = one dependent chain per work-item (latency exposed, CDNA3-paper kernel); 8 saturates FP32 XVEs
ILPS=${ILPS:-"1 8"}
MIN_WG=1
MAX_WG=256   # 32 Xe-cores x 8 XVEs = 256 XVEs
STEP_WG=${STEP_WG:-1}
SG=16        # Xe2-HPG SIMD16 sub-group size

for OP in V_ADD1 V_ADD2 V_MUL1 V_MUL2; do
  for DT in fp64 fp32 fp16 bf16; do
  for ILP in ${ILPS}; do
    echo "[INFO] Running ${OP} ${DT} ILP ${ILP} GPU-wide sweep"
    ${BIN} \
        --device ${DEVICE} \
        --operations ${OP} \
        --ilp ${ILP} \
        --vector-data-type ${DT} \
        --min-subgroup ${SG} \
        --max-subgroup ${SG} \
        --step-subgroup 1 \
        --min-workgroup ${MIN_WG} \
        --max-workgroup ${MAX_WG} \
        --step-workgroup ${STEP_WG} \
        2>&1 | tee ../outputs/batch_${OP}_${DT}_gpuWide_ilp${ILP}.out
  done
  done
done

#!/bin/bash
# Batch run: V_ADD and V_MUL vector operations, all precisions, GPU-wide sweep
# Intel ARC Pro B70 (Xe2-HPG)

mkdir -p ../../outputs/intel_b70

BIN=../../../bin/intel_b70_bench
DEVICE=0
MIN_WG=1
MAX_WG=256   # 32 Xe-cores x 8 XVEs = 256 XVEs
STEP_WG=1
SG=16        # Xe2-HPG SIMD16 sub-group size

for OP in V_ADD1 V_ADD2 V_MUL1 V_MUL2; do
  for DT in fp64 fp32 fp16 bf16; do
    echo "[INFO] Running ${OP} ${DT} GPU-wide sweep"
    ${BIN} \
        --device ${DEVICE} \
        --operations ${OP} \
        --vector-data-type ${DT} \
        --min-subgroup ${SG} \
        --max-subgroup ${SG} \
        --step-subgroup 1 \
        --min-workgroup ${MIN_WG} \
        --max-workgroup ${MAX_WG} \
        --step-workgroup ${STEP_WG} \
        2>&1 | tee ../../outputs/intel_b70/batch_${OP}_${DT}_gpuWide.out
  done
done

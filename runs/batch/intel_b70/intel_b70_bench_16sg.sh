#!/bin/bash
# Convenience script: run all 7 vector ops at fp32, 16 sub-groups/WG, GPU-wide.
# Produces a quick end-to-end performance snapshot of the ARC Pro B70.

mkdir -p ../../outputs/intel_b70

BIN=../../../bin/intel_b70_bench
DEVICE=0

for OP in V_ADD1 V_ADD2 V_MUL1 V_MUL2 V_FMA1 V_FMA2 V_FMA3; do
  echo "[INFO] Running ${OP} fp32 16sg gpuWide"
  ${BIN} \
      --device ${DEVICE} \
      --operations ${OP} \
      --vector-data-type fp32 \
      --min-subgroup 16 \
      --max-subgroup 16 \
      --step-subgroup 1 \
      --min-workgroup 1 \
      --max-workgroup 320 \
      --step-workgroup 1 \
      2>&1 | tee ../../outputs/intel_b70/${OP}_fp32_16sg_gpuWide.out
done

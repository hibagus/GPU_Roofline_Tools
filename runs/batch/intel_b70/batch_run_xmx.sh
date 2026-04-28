#!/bin/bash
# Batch runner: XMX (Joint Matrix) benchmarks — all dtypes, both sweep modes

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS="${SCRIPT_DIR}/../scripts/intel_b70"

echo "[BATCH] Starting XMX benchmarks at $(date)"

for dtype in bf16 fp16 tf32 int8; do
    echo "[BATCH] XMX ${dtype} gpuWide"
    bash "${SCRIPTS}/run_xmx_${dtype}_gpuWide.sh"
    echo "[BATCH] XMX ${dtype} singleCU"
    bash "${SCRIPTS}/run_xmx_${dtype}_singleCU.sh"
done

echo "[BATCH] XMX benchmarks complete at $(date)"

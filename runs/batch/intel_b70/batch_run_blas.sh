#!/bin/bash
# Batch runner: oneMKL GEMM benchmarks — fp32, fp16, bf16 (4096×4096×4096)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS="${SCRIPT_DIR}/../scripts/intel_b70"

echo "[BATCH] Starting oneMKL GEMM benchmarks at $(date)"

for dtype in fp32 fp16 bf16; do
    echo "[BATCH] M_BLAS ${dtype}"
    bash "${SCRIPTS}/run_blas_${dtype}.sh"
done

echo "[BATCH] oneMKL GEMM benchmarks complete at $(date)"

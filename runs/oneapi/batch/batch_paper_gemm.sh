#!/bin/bash
# oneMKL GEMM/GEMV sweep for the B70 characterization, mirroring the MI300X hipBLASLt/rocBLAS batches
# (runs/rocm/batch/batch_run_*.sh): square GEMM M=N=K=S and GEMV as GEMM with N=1 (M=K=S), no transposes,
# every mult/accum/scale combination oneMKL offers, with a 1 Hz power/clock monitor.
# Each run: 10 s idle, the GEMM (one warm-up, then >= ITERS calls and >= MINTIME s of timed calls), 10 s idle,
# then COOL s of cool-down (as run_workload_monitor.sh: 10 / 10 / 60).
# Sizes whose A+B+C would exceed MAXGIB GiB are skipped (B70: 32 GB).
# Usage: bash batch_paper_gemm.sh DEVICE OUTDIR
set -u
DEVICE=$1; OUT=$2
ITERS=${ITERS:-3}; MINTIME=${MINTIME:-20}; COOL=${COOL:-30}; MAXGIB=${MAXGIB:-28}
GEMM_SIZES=${GEMM_SIZES:-"1024 2048 4096 8192 16384 32768"}
GEMV_SIZES=${GEMV_SIZES:-"4096 8192 16384 32768 65536 98304"}
COMBOS=${COMBOS:-"fp64/fp64/fp64 fp32/fp32/fp32 tf32/fp32/fp32 fp16/fp32/fp32 fp16/fp16/fp16 bf16/fp32/fp32 bf16/bf16/fp32 int8/int32/int32"}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$HERE/../../../bin/intel_b70_bench"
MON="$HERE/../../../monitors/oneapi/intel_xe_power_clock_temp.sh"
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:*}
mkdir -p "$OUT"
bash "$MON" > "$OUT/monitor_gemm_dev$DEVICE.csv" &
MONPID=$!
trap 'kill $MONPID 2>/dev/null' EXIT

bytes() { case $1 in fp64) echo 8;; fp32|tf32|int32) echo 4;; fp16|bf16) echo 2;; int8) echo 1;; esac; }

run() {  # run NAME M N K mult accum scale
    local name=$1 M=$2 N=$3 K=$4 mu=$5 ac=$6 sc=$7
    local need=$(( ( (M*K + K*N) * $(bytes $mu) + M*N * $(bytes $ac) ) >> 20 ))
    if [ $need -gt $((MAXGIB * 1024)) ]; then
        echo "[BATCH] $(date -u +%FT%TZ) skip  $name (needs $need MiB)"; return
    fi
    echo "[BATCH] $(date -u +%FT%TZ) idle0 $name"; sleep 10
    echo "[BATCH] $(date -u +%FT%TZ) start $name"
    "$BIN" --device "$DEVICE" --operations M_BLAS --matrix-mult-type $mu --matrix-accum-type $ac \
        --matrix-scale-type $sc --dim-M $M --dim-N $N --dim-K $K --blas-iters $ITERS --blas-min-time $MINTIME \
        > "$OUT/$name.out" 2>&1
    local rc=$?
    echo "[BATCH] $(date -u +%FT%TZ) end   $name rc=$rc"
    sleep 10; echo "[BATCH] $(date -u +%FT%TZ) idle1 $name"; sleep "$COOL"
}

for combo in $COMBOS; do
    IFS=/ read -r mu ac sc <<< "$combo"
    tag="${mu}_${ac}_${sc}"
    for S in $GEMM_SIZES; do run "gemm_${tag}_${S}" $S $S $S $mu $ac $sc; done
    for S in $GEMV_SIZES; do run "gemv_${tag}_${S}" $S 1 $S $mu $ac $sc; done
done
echo "[BATCH] $(date -u +%FT%TZ) DONE gemm dev$DEVICE"
touch "$OUT/DONE_gemm_dev$DEVICE"

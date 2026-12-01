#!/bin/bash
# Compute-ceiling sweeps for the B70 characterization (vector ALU and XMX), with a 1 Hz power/clock monitor.
# Usage: bash batch_paper_compute.sh PART DEVICE OUTDIR
#   PART vector  : 7 vector ops x {fp32, fp16 (SG16 and SG32), bf16}, ILP 1 and saturating, GPU-wide
#   PART fp64    : 7 vector ops x fp64, ILP 1 and 4, GPU-wide
#   PART xmx     : XMX bf16/fp16/tf32/int8, ILP 1 and 4, GPU-wide and on one Xe core
#   PART singlecu: V_FMA3 on one Xe core (1 work-group, 1-64 sub-groups), all types, ILP 1 and saturating
# GPU-wide sweeps use 16 sub-groups per work-group and 8-256 work-groups in steps of 8.
set -u
PART=$1; DEVICE=$2; OUT=$3
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$HERE/../../../bin/intel_b70_bench"
MON="$HERE/../../../monitors/oneapi/intel_xe_power_clock_temp.sh"
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:*}
mkdir -p "$OUT"
bash "$MON" > "$OUT/monitor_${PART}.csv" &
MONPID=$!
trap 'kill $MONPID 2>/dev/null' EXIT

run() {  # run NAME ARGS...
    local name=$1; shift
    echo "[BATCH] $(date -u +%FT%TZ) start $name"
    "$BIN" --device "$DEVICE" "$@" > "$OUT/$name.out" 2>&1
    echo "[BATCH] $(date -u +%FT%TZ) end   $name"
}
wide()   { run "$1" "${@:2}" --min-subgroup 16 --max-subgroup 16 --min-workgroup 8 --max-workgroup 256 --step-workgroup 8; }
onecu()  { run "$1" "${@:2}" --min-subgroup 1 --max-subgroup "${MAXSG:-64}" --min-workgroup 1 --max-workgroup 1; }

VOPS="V_FMA3 V_FMA2 V_FMA1 V_ADD2 V_ADD1 V_MUL2 V_MUL1"
case $PART in
vector)
    for op in $VOPS; do
        for ilp in 1 16; do wide "${op}_fp32_sg16_ilp$ilp" --operations $op --vector-data-type fp32 --ilp $ilp; done
        for ilp in 1 8;  do wide "${op}_fp16_sg32_ilp$ilp" --operations $op --vector-data-type fp16 --subgroup-size 32 --ilp $ilp; done
        for ilp in 1 16; do wide "${op}_fp16_sg16_ilp$ilp" --operations $op --vector-data-type fp16 --ilp $ilp; done
        for ilp in 1 16; do wide "${op}_bf16_sg16_ilp$ilp" --operations $op --vector-data-type bf16 --ilp $ilp; done
    done ;;
fp64)
    for op in $VOPS; do for ilp in 1 4; do wide "${op}_fp64_sg16_ilp$ilp" --operations $op --vector-data-type fp64 --ilp $ilp; done; done ;;
xmx)
    for t in bf16 fp16 tf32 int8; do for ilp in 1 4; do
        wide  "M_WMMA_${t}_wide_ilp$ilp"  --operations M_WMMA --matrix-mult-type $t --ilp $ilp
        onecu "M_WMMA_${t}_onecu_ilp$ilp" --operations M_WMMA --matrix-mult-type $t --ilp $ilp
    done; done ;;
singlecu)
    for ilp in 1 16; do onecu "V_FMA3_fp32_sg16_onecu_ilp$ilp" --operations V_FMA3 --vector-data-type fp32 --ilp $ilp; done
    for ilp in 1 4;  do onecu "V_FMA3_fp64_sg16_onecu_ilp$ilp" --operations V_FMA3 --vector-data-type fp64 --ilp $ilp; done
    for ilp in 1 8;  do MAXSG=32 onecu "V_FMA3_fp16_sg32_onecu_ilp$ilp" --operations V_FMA3 --vector-data-type fp16 --subgroup-size 32 --ilp $ilp; done
    for ilp in 1 16; do onecu "V_FMA3_bf16_sg16_onecu_ilp$ilp" --operations V_FMA3 --vector-data-type bf16 --ilp $ilp; done ;;
*) echo "unknown PART $PART"; exit 1 ;;
esac
echo "[BATCH] $(date -u +%FT%TZ) DONE $PART"
touch "$OUT/DONE_$PART"

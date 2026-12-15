#!/bin/bash
# Steady-state power runs for the B70 characterization: one large oneMKL GEMM per precision, held for HOLD seconds,
# with the 1 Hz power/clock/temperature monitor, so that power, clock and temperature reach a steady state.
# Part 1: each GPU alone, every precision. Part 2: both GPUs at once (whole-host load), for the combos in BOTH_COMBOS.
# Each run: 10 s idle, the GEMM (one warm-up, then timed calls until HOLD s), 10 s idle, COOL s of cool-down.
# Usage: bash batch_paper_power.sh OUTDIR
set -u
OUT=$1
HOLD=${HOLD:-300}; COOL=${COOL:-60}; S=${S:-8192}
DEVICES=${DEVICES:-"0 1"}
COMBOS=${COMBOS:-"fp64/fp64/fp64 fp32/fp32/fp32 tf32/fp32/fp32 fp16/fp32/fp32 bf16/fp32/fp32 int8/int32/int32"}
BOTH_COMBOS=${BOTH_COMBOS:-"bf16/fp32/fp32 fp32/fp32/fp32"}
PARTS=${PARTS:-"1 2"}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$HERE/../../../bin/intel_b70_bench"
MON="$HERE/../../../monitors/oneapi/intel_xe_power_clock_temp.sh"
export ONEAPI_DEVICE_SELECTOR=${ONEAPI_DEVICE_SELECTOR:-level_zero:*}
mkdir -p "$OUT"; cd "$OUT"
bash "$MON" > monitor_power.csv &
MONPID=$!
trap 'kill $MONPID 2>/dev/null' EXIT
log() { echo "[BATCH] $(date -u +%FT%TZ) $*" | tee -a batch.log; }

gemm() {  # gemm DEVICE mult accum scale OUTFILE
    "$BIN" --device "$1" --operations M_BLAS --matrix-mult-type "$2" --matrix-accum-type "$3" \
        --matrix-scale-type "$4" --dim-M $S --dim-N $S --dim-K $S --blas-iters 3 --blas-min-time $HOLD > "$5" 2>&1
}

[[ " $PARTS " == *" 1 "* ]] && for combo in $COMBOS; do
    IFS=/ read -r mu ac sc <<< "$combo"
    for d in $DEVICES; do
        name="power_${mu}_${ac}_${sc}_${S}_dev$d"
        log "idle0 $name"; sleep 10
        log "start $name"; gemm $d $mu $ac $sc "$name.out"; log "end   $name rc=$?"
        sleep 10; log "idle1 $name"; sleep "$COOL"
    done
done

[[ " $PARTS " == *" 2 "* ]] && for combo in $BOTH_COMBOS; do
    IFS=/ read -r mu ac sc <<< "$combo"
    name="power_${mu}_${ac}_${sc}_${S}_both"
    log "idle0 $name"; sleep 10
    log "start $name"
    gemm 0 $mu $ac $sc "${name}_dev0.out" & P0=$!
    gemm 1 $mu $ac $sc "${name}_dev1.out" & P1=$!
    wait $P0; r0=$?; wait $P1; r1=$?
    log "end   $name rc=$r0,$r1"
    sleep 10; log "idle1 $name"; sleep "$COOL"
done
log "DONE power"
touch DONE_power

#!/bin/bash
# Communication batch for a two-GPU Intel host (paper section 6), with the 1 Hz power/clock monitor.
# Part 1 mirrors the CDNA3 artifact's TransferBench p2p table: every host<->GPU and GPU<->GPU pair, one direction and
# both directions, at 128 MiB, 1 GiB and 8 GiB (64 GB does not fit a 32 GB card), using intel_xe_mem --test xfer / d2d.
# Each point repeats the transfer for about HOLD seconds so the power samples cover a steady state.
# Part 2 (extension, not in the CDNA3 paper): both GPUs talking to the host at once (host-side aggregate).
# Part 3 (extension): GPU-aware Intel MPI point-to-point and collectives between the two GPUs (IMB-MPI1-GPU,
# device buffers, one rank per GPU), as used by multi-GPU applications.
# Usage: batch_paper_comm.sh OUTDIR    (BIN = intel_xe_mem, MON = power monitor script)
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1   # before set -u: setvars reads unset variables
set -u
OUT=$1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN=${BIN:-$HOME/xemem/intel_xe_mem}
MON=${MON:-$HERE/../../../monitors/oneapi/intel_xe_power_clock_temp.sh}
HOLD=${HOLD:-15}; GAP=${GAP:-10}
SIZES=${SIZES:-"134217728 1073741824 8589934592"}
PARTS=${PARTS:-"1 2 3"}
IMB_LIST=${IMB_LIST:-"PingPong Exchange Sendrecv Allreduce Allgather Reduce_scatter Alltoall Bcast"}
IMB_MSGLOG=${IMB_MSGLOG:-2:30}
IMB_MEM=${IMB_MEM:-8}   # GB per rank; IMB stops at 512 MiB without it
export ONEAPI_DEVICE_SELECTOR='level_zero:*'
mkdir -p "$OUT"; cd "$OUT"
bash "$MON" > monitor_comm.csv & MPID=$!
trap 'kill $MPID 2>/dev/null' EXIT
log() { echo "[BATCH] $(date -u +%FT%TZ) $*" | tee -a batch.log; }
# reps so one point lasts about HOLD s at RATE GB/s
reps() { local b=$1 rate=$2; local r=$(( HOLD * rate * 1000000000 / b )); [ $r -lt 3 ] && r=3; echo $r; }

run() {  # run TAG ARGS...   (SKIP = extended regex of tags to skip)
    local tag=$1; shift
    if [ -n "${SKIP:-}" ] && [[ $tag =~ $SKIP ]]; then log "skip  $tag"; return; fi
    sleep "$GAP"; log "start $tag"
    "$BIN" "$@" > "$tag.csv" 2> "$tag.err"; local rc=$?
    log "end   $tag rc=$rc"
}

# ---- Part 1: pairs
[[ " $PARTS " == *" 1 "* ]] && for S in $SIZES; do
    for d in 0 1; do
        run xfer_h2d_dev${d}_$S        --test xfer --op h2d       --device $d --min $S --max $S --reps $(reps $S 56)
        run xfer_d2h_dev${d}_$S        --test xfer --op d2h       --device $d --min $S --max $S --reps $(reps $S 57)
        run xfer_bidir_dev${d}_$S      --test xfer --op bidir     --device $d --min $S --max $S --reps $(reps $S 28)
        run xfer_bidir_ccs_dev${d}_$S  --test xfer --op bidir_ccs --device $d --min $S --max $S --reps $(reps $S 30)
    done
    # d2d runs same-device, push, pull and both directions in one process, each case ~HOLD s at peer rate (~35 GB/s)
    run d2d_0to1_$S --test d2d --device 0 --device2 1 --min $S --max $S --reps $(reps $S 35)
    run d2d_1to0_$S --test d2d --device 1 --device2 0 --min $S --max $S --reps $(reps $S 35)
done

# ---- Part 2: both GPUs and the host at once (1 GiB)
S=1073741824
[[ " $PARTS " == *" 2 "* ]] && for op in h2d d2h bidir; do
    sleep "$GAP"; log "start concurrent_${op}"
    "$BIN" --test xfer --op $op --device 0 --min $S --max $S --reps $(reps $S 28) > concurrent_${op}_dev0.csv 2> concurrent_${op}_dev0.err &
    p0=$!
    "$BIN" --test xfer --op $op --device 1 --min $S --max $S --reps $(reps $S 28) > concurrent_${op}_dev1.csv 2> concurrent_${op}_dev1.err &
    p1=$!
    wait $p0; r0=$?; wait $p1; r1=$?
    log "end   concurrent_${op} rc=$r0/$r1"
done

# ---- Part 3: GPU-aware MPI between the two GPUs
# Intel MPI 2021.18 with compute-runtime 26.40 on B70: with GPU IPC on, PingPong/Sendrecv/Alltoall fail above the
# eager size (pidfd_getfd on the peer fails with EBADF: the fd number is not open in the peer; ptrace_scope is not
# the cause; I_MPI_OFFLOAD_FAST_MEMCPY=0 avoids it);
# with I_MPI_OFFLOAD_IPC=0 those work (host staging) but Allreduce fails in zexMemOpenIpcHandles. Run both ways.
export I_MPI_OFFLOAD=1 I_MPI_DEBUG=3
[[ " $PARTS " == *" 3 "* ]] && for b in $IMB_LIST; do
    sleep "$GAP"; log "start imb_$b"
    mpirun -n 2 IMB-MPI1-GPU $b -mem_alloc_type device -msglog $IMB_MSGLOG -mem $IMB_MEM -npmin 2 -iter_policy off -iter 200 -time 600 \
        > imb_$b.out 2>&1; rc=$?
    log "end   imb_$b rc=$rc"
done
sleep "$GAP"
log "DONE comm"
touch DONE_comm

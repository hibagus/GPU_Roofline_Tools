#!/bin/bash
# Paper memory batch for one Intel GPU: latency, bandwidth vs working set, SLM, host transfers, device-to-device.
# Usage: batch_paper_memory.sh DEVICE OUTDIR [LAUNCHES]   (LAUNCHES = process launches per configuration, default 3)
# Needs: intel_xe_mem (BIN, default ./intel_xe_mem) and the 1 Hz power/clock monitor (MON, optional).
DEV=${1:-0}; OUT=${2:-./mem_out}; L=${3:-3}
BIN=${BIN:-./intel_xe_mem}; MON=${MON:-}
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
export ONEAPI_DEVICE_SELECTOR='level_zero:*'   # keep both GPUs visible to L0 (peer present -> device USM uncompressed)
mkdir -p "$OUT"; cd "$OUT"
[ -n "$MON" ] && { bash "$MON" > "monitor_dev${DEV}.csv" & MPID=$!; }
run() { local tag=$1; shift; for l in $(seq 1 $L); do "$BIN" --device $DEV "$@" > "${tag}_dev${DEV}_l${l}.csv" 2> "${tag}_dev${DEV}_l${l}.err"; done; echo "$(date -u +%T) $tag"; }
# latency
run lat_random   --test latency --min 4096 --max 2147483648 --steps 2 --reps 3
run lat_pagelocal --test latency --variant pagelocal --min 4194304 --max 2147483648 --steps 1 --reps 3
run lat_stride2m --test latency --stride 2097152 --min 4194304 --max 2147483648 --steps 1 --reps 3 --chase 200000
run slmlat       --test slmlat --min 1024 --max 131072 --steps 1 --reps 5
# bandwidth: whole GPU (aggregate working set), whole GPU private per-core sets, one Xe core
for op in read write copy triad; do
  run bw_${op}_part --test bw --op $op --nwg 32 --min 16384 --max 2147483648 --reps 5
  run bw_${op}_priv --test bw --op $op --mapping private --nwg 32 --min 16384 --max 67108864 --reps 5
  run bw_${op}_core --test bw --op $op --nwg 1 --min 16384 --max 1073741824 --reps 5 --gb 2
done
run bw_read_part_gather --test bw --op read --load gather --nwg 32 --min 16384 --max 2147483648 --reps 5
run bw_read_priv_gather --test bw --op read --load gather --mapping private --nwg 32 --min 16384 --max 67108864 --reps 5
run bw_read_core_gather --test bw --op read --load gather --nwg 1 --min 16384 --max 1073741824 --reps 5 --gb 2
for n in 1 2 4 8 16 32; do run bw_read_priv64k_nwg$n --test bw --op read --mapping private --nwg $n --min 65536 --max 65536 --reps 5 --gb 4; done
for n in 1 2 4 8 16 32; do run bw_read_priv1m_nwg$n --test bw --op read --mapping private --nwg $n --min 1048576 --max 1048576 --reps 5 --gb 4; done
for wg in 128 256 512 1024; do run bw_read_core_l2_wg$wg --test bw --op read --nwg 1 --wg $wg --min 16777216 --max 16777216 --reps 5 --gb 1
                               run bw_read_core_dram_wg$wg --test bw --op read --nwg 1 --wg $wg --min 1073741824 --max 1073741824 --reps 3 --gb 1; done
NEOReadDebugKeys=1 OverrideL1CachePolicyInSurfaceStateAndStateless=1 run bw_read_priv_L1UC --test bw --op read --mapping private --nwg 32 --min 16384 --max 4194304 --reps 5
NEOReadDebugKeys=1 OverrideL1CachePolicyInSurfaceStateAndStateless=1 run bw_read_core_L1UC --test bw --op read --nwg 1 --min 16384 --max 4194304 --reps 5 --gb 2
ZE_AFFINITY_MASK=$DEV run bw_read_part_compressed --test bw --op read --device 0 --nwg 32 --min 16777216 --max 2147483648 --reps 5
# SLM bandwidth
run slmbw_gpu  --test slmbw --nwg 32 --reps 5
run slmbw_core --test slmbw --nwg 1 --reps 5 --gb 1
# host <-> device
for op in h2d d2h bidir bidir_ccs; do run xfer_${op}_pinned --test xfer --op $op --min 4096 --max 2147483648 --reps 5; done
for op in h2d d2h; do run xfer_${op}_pageable --test xfer --op $op --pageable --min 4096 --max 2147483648 --reps 3; done
# device <-> device (DEV -> the other GPU)
run d2d --test d2d --device2 $((1 - DEV)) --min 65536 --max 1073741824 --reps 5
[ -n "$MON" ] && kill $MPID
echo done > DONE_dev${DEV}

#!/usr/bin/env bash
# Run one measurement step on one GPU with a telemetry sidecar and a manifest.
#
# Usage: run_step.sh --name NAME --gpu IDX --config {B200,B300-1100W,B300-1000W,H200} --out RESULTS_ROOT
#                    [--expect-power W] [--lock FILE] [--lock-mode shared|exclusive] -- COMMAND ARGS...
# - Waits on the node's queue lock if --lock is given (shared mode for co-tenancy protocols).
# - Refuses to run when the GPU's enforced power limit differs from --expect-power (config-label guard).
# - Samples every GPU on the node at 100 ms (power, clocks, temperature, utilization, throttle reasons), so
#   co-tenant load is on record. Writes manifest.json with git commit, binary md5, command, times and exit code.
# - Under WSL (detected from /proc/version) nvidia-smi may not report some fields. There the guard accepts
#   --expect-power none, unsupported telemetry fields are dropped one by one, and if no telemetry works the step runs
#   without it. Everything dropped is recorded in the manifest. Outside WSL the strict behaviour is unchanged.
set -euo pipefail
name= gpu= cfg= root= expect= lock= lmode=shared
while [[ $# -gt 0 ]]; do case $1 in
  --name) name=$2; shift 2;; --gpu) gpu=$2; shift 2;; --config) cfg=$2; shift 2;; --out) root=$2; shift 2;;
  --expect-power) expect=$2; shift 2;; --lock) lock=$2; shift 2;; --lock-mode) lmode=$2; shift 2;;
  --) shift; break;; *) echo "unknown arg $1" >&2; exit 1;; esac; done
[[ -n $name && -n $gpu && -n $cfg && -n $root && $# -gt 0 ]] || { echo "missing required args" >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
stamp=$(date -u +%Y%m%dT%H%M%SZ)
dir="$root/$cfg/$name/$stamp"; mkdir -p "$dir"

if [[ -n $lock ]]; then
  exec 9>>"$lock"
  if [[ $lmode == exclusive ]]; then flock -x -w 3600 9; else flock -s -w 3600 9; fi
fi

# nvidia-smi indexes GPUs in PCI order; make CUDA use the same order so the guard and the run see the same GPU.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader | tr -d ' ')
enforced=$(nvidia-smi -i "$gpu" --query-gpu=enforced.power.limit --format=csv,noheader,nounits | tr -d ' ')
wsl=0; grep -qi microsoft /proc/version 2>/dev/null && wsl=1
[[ $expect == none ]] && expect=
if [[ -n $expect ]] && ! awk -v a="$enforced" -v b="$expect" 'BEGIN{exit !(a+0>=b-1 && a+0<=b+1)}'; then
  echo "power limit guard: GPU $gpu enforces ${enforced} W, config $cfg expects ${expect} W; refusing" | tee "$dir/REFUSED"
  exit 4
fi

# Telemetry fields are validated once (an invalid field would otherwise leave an empty file unnoticed).
fields=timestamp,index,uuid,power.draw,power.draw.instant,enforced.power.limit,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,utilization.memory,memory.used,clocks_event_reasons.active
nvidia-smi --query-gpu=$fields --format=csv,nounits >/dev/null 2>&1 || fields=${fields/power.draw.instant,/}
dropped=
if [[ $wsl == 1 ]]; then
  for f in ${fields//,/ }; do
    nvidia-smi --query-gpu=$f --format=csv,nounits >/dev/null 2>&1 || { dropped="$dropped $f"; fields=$(echo ",$fields," | sed "s/,$f,/,/; s/^,//; s/,$//"); }
  done
fi
tpid=
if [[ -n $fields ]] && nvidia-smi --query-gpu=$fields --format=csv,nounits >/dev/null 2>&1; then
  nvidia-smi --query-gpu=$fields --format=csv,nounits -lms 100 >"$dir/telemetry.csv" &
  tpid=$!
elif [[ $wsl == 1 ]]; then
  dropped="$dropped ALL"; echo "telemetry unavailable under WSL; running without it" | tee "$dir/TELEMETRY_UNAVAILABLE"
else
  echo "telemetry query fails: $fields" | tee "$dir/REFUSED"; exit 5
fi
trap '[[ -n $tpid ]] && kill $tpid 2>/dev/null || true' EXIT
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv >"$dir/coapps-start.csv" 2>&1 || true

bin=$(command -v "$1" || echo "$1")
t0=$(date -u +%FT%TZ); set +e
CUDA_VISIBLE_DEVICES=$gpu "$@" >"$dir/stdout.txt" 2>"$dir/stderr.txt"; rc=$?
set -e; t1=$(date -u +%FT%TZ)
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv >"$dir/coapps-end.csv" 2>&1 || true
[[ -n $tpid ]] && kill $tpid 2>/dev/null || true

python3 - "$dir/manifest.json" "$@" <<PY
import json, sys
json.dump({"name": "$name", "config": "$cfg", "gpu_index": "$gpu", "enforced_power_w": "$enforced", "gpu_uuid": "$uuid",
           "expect_power_w": "$expect", "start_utc": "$t0", "end_utc": "$t1", "exit_code": $rc,
           "command": sys.argv[2:],
           "binary_md5": "$(md5sum "$bin" 2>/dev/null | cut -d' ' -f1)",
           "kit_commit": "$(git -C "$here" rev-parse --short HEAD 2>/dev/null || echo unknown)",
           "kit_dirty": "$(git -C "$here" status --porcelain 2>/dev/null | head -c1 | wc -c)",
           "kit_src_md5": "$(cd "$here/../.." && cat $(ls apps/cuda/*.cu include/GPU_Roofline_Tools/utils/cuda/*.h runs/cuda/*.sh 2>/dev/null) | md5sum | cut -d' ' -f1)",
           "lock": "$lock", "lock_mode": "$lmode", "wsl": $wsl, "telemetry_fields": "$fields",
           "telemetry_dropped": "${dropped# }"}, open(sys.argv[1], "w"), indent=1)
PY
echo "$dir (rc=$rc)"
exit $rc

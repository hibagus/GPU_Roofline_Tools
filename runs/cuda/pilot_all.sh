#!/usr/bin/env bash
# Run pilot steps in sequence, each under its own SHARED hold of the node queue lock (the co-tenancy protocol).
# Usage: pilot_all.sh LOCKFILE GPU CONFIG ROOT BIN EXPECT_W STEP...   Writes ROOT/pilot_all.done when finished.
lock=$1 gpu=$2 cfg=$3 root=$4 bin=$5 expect=$6; shift 6
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$root"
rm -f "$root/pilot_all.done"   # a marker from an earlier sequence must not signal this one
for step in "$@"; do
  echo "[$(date -u +%T)] step $step: waiting for shared lock"
  ( exec 5>>"$lock" || exit 9; flock -s -w 600 5 || { echo "lock failed (use a local, non-NFS lock file)"; exit 9; }
    echo "[$(date -u +%T)] step $step: running"
    "$here/pilot.sh" "$step" --gpu "$gpu" --config "$cfg" --root "$root" --bin "$bin" --expect-power "$expect" )
  rc=$?; echo "[$(date -u +%T)] step $step: finished rc=$rc"
done
date -u +%FT%TZ > "$root/pilot_all.done"

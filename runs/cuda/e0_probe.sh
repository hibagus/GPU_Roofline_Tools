#!/usr/bin/env bash
# E0 platform probe: read-only node and GPU inventory. Writes into OUTDIR. Needs no root and changes nothing.
# Usage: e0_probe.sh OUTDIR
set -u
out=${1:?usage: e0_probe.sh OUTDIR}; mkdir -p "$out"
cap() { local f=$1; shift; { echo "# $*"; "$@"; } >"$out/$f" 2>&1 || true; }
cap os.txt          cat /etc/os-release
cap kernel.txt      uname -a
cap cpu.txt         lscpu
cap numa.txt        numactl -H
cap mem.txt         free -g
cap nvsmi-q.txt     nvidia-smi -q
cap nvsmi-topo.txt  nvidia-smi topo -m
cap nvlink.txt      nvidia-smi nvlink -s
cap nvcc.txt        nvcc --version
cap fm.txt          bash -c 'nv-fabricmanager --version 2>/dev/null || dpkg -l | grep -i -E "fabricmanager|nvlsm" || rpm -qa | grep -i fabricmanager'
cap driver-pkgs.txt bash -c 'dpkg -l | grep -i -E "nvidia-(driver|compute|utils|kernel)|cuda-(toolkit|compat|drivers)" || true'
cap gpus.csv nvidia-smi --format=csv --query-gpu=index,name,pci.bus_id,driver_version,vbios_version,compute_cap,memory.total,power.limit,power.default_limit,power.min_limit,power.max_limit,enforced.power.limit,clocks.max.sm,clocks.max.mem,ecc.mode.current,persistence_mode,mig.mode.current,pcie.link.gen.max,pcie.link.width.max
# Matching gate: summary of the versions that must be identical on both nodes before any measurement counts.
{
  echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u | tr '\n' ' ')"
  echo "vbios=$(nvidia-smi --query-gpu=vbios_version --format=csv,noheader | sort -u | tr '\n' ' ')"
  echo "cuda_toolkit=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
  echo "fabricmanager=$(head -2 "$out/fm.txt" | tail -1)"
  echo "persistence=$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader | sort -u | tr '\n' ' ')"
  echo "ecc=$(nvidia-smi --query-gpu=ecc.mode.current --format=csv,noheader | sort -u | tr '\n' ' ')"
} >"$out/versions.txt"
cat "$out/versions.txt"

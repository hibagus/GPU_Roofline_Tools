#!/usr/bin/env bash
# QUDA (develop branch; lattice QCD solvers), single GPU, Wilson / clover / staggered only, all precisions
# (double / single / half for mixed-precision solvers). One build per GPU arch. CPU only, low priority.
# Usage: build_quda.sh APPS_ROOT [CUDA_ROOT] ["100 103"] [REF]
set -euo pipefail
root=$1; cuda=${2:-/usr/local/cuda-13.3}; archs=${3:-"100 103"}; ref=${4:-develop}
export PATH=$cuda/bin:$PATH
J=${J:-24}; src=$root/src/quda
[[ -d $src ]] || git clone -q --depth 1 -b "$ref" https://github.com/lattice/quda.git "$src"
for a in $archs; do
  out=$root/build/sm_$a; b=$out/quda-cmake; mkdir -p "$b"; log=$out/quda.log
  nice -n 19 cmake -S "$src" -B "$b" -DCMAKE_BUILD_TYPE=RELEASE -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_$a \
    -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DQUDA_MPI=OFF -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_WILSON=ON \
    -DQUDA_DIRAC_CLOVER=ON -DQUDA_DIRAC_STAGGERED=ON -DQUDA_DOWNLOAD_EIGEN=ON -DQUDA_BUILD_ALL_TESTS=ON > "$log" 2>&1 \
  && nice -n 19 cmake --build "$b" -j "$J" >> "$log" 2>&1 && echo "sm_$a quda ok ($b/tests)" \
  || echo "sm_$a quda FAILED (see $log)"
done

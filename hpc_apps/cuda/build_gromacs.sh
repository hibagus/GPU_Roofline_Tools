#!/usr/bin/env bash
# GROMACS (CUDA, mixed precision = the normal GPU build; FP64-insensitive control), one build per GPU arch.
# CPU only, low priority. No MPI (thread-MPI), own FFTW.
# Usage: build_gromacs.sh APPS_ROOT [CUDA_ROOT] ["100 103"] [TAG]
set -euo pipefail
root=$1; cuda=${2:-/usr/local/cuda-13.3}; archs=${3:-"100 103"}; tag=${4:-v2026.4}
export PATH=$cuda/bin:$PATH
J=${J:-24}; src=$root/src/gromacs
[[ -d $src ]] || git clone -q --depth 1 -b "$tag" https://gitlab.com/gromacs/gromacs.git "$src"
for a in $archs; do
  out=$root/build/sm_$a; b=$out/gromacs-cmake; inst=$out/gromacs; mkdir -p "$b"; log=$out/gromacs.log
  nice -n 19 cmake -S "$src" -B "$b" -DCMAKE_BUILD_TYPE=Release -DGMX_GPU=CUDA -DCMAKE_CUDA_ARCHITECTURES=$a \
    -DCUDAToolkit_ROOT="$cuda" -DGMX_BUILD_OWN_FFTW=ON -DGMX_MPI=OFF -DGMX_SIMD=AVX_512 -DREGRESSIONTEST_DOWNLOAD=OFF \
    -DCMAKE_INSTALL_PREFIX="$inst" > "$log" 2>&1 \
  && nice -n 19 cmake --build "$b" -j "$J" >> "$log" 2>&1 && nice -n 19 cmake --install "$b" >> "$log" 2>&1 \
  && echo "sm_$a gromacs ok ($inst/bin/gmx)" || echo "sm_$a gromacs FAILED (see $log)"
done

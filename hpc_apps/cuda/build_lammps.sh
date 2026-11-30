#!/usr/bin/env bash
# LAMMPS (KOKKOS, CUDA) in double / mixed / single precision, one build per GPU arch. CPU only, low priority.
# Packages: KOKKOS + MANYBODY (EAM, Tersoff) + MOLECULE + KSPACE (PPPM, cuFFT) + RIGID (shake, rhodo) + REAXFF. No MPI (single-GPU pilot).
# Usage: build_lammps.sh APPS_ROOT [CUDA_ROOT] ["100 103"] ["double mixed single"]
set -euo pipefail
root=$1; cuda=${2:-/usr/local/cuda-13.3}; archs=${3:-"100 103"}; precs=${4:-"double mixed single"}
export PATH=$cuda/bin:$PATH CUDACXX=$cuda/bin/nvcc
J=${J:-24}; src=$root/src/lammps
for a in $archs; do for p in $precs; do
  b=$root/build/sm_$a/lammps-$p-cmake; out=$root/build/sm_$a; mkdir -p "$b"; log=$out/lammps-$p.log
  nice -n 19 cmake -S "$src/cmake" -B "$b" -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=no -DBUILD_OMP=yes \
    -DPKG_KOKKOS=yes -DKokkos_ENABLE_CUDA=yes -DKokkos_ENABLE_OPENMP=yes -DKokkos_ARCH_BLACKWELL$a=yes \
    -DKokkos_ARCH_NATIVE=yes -DKOKKOS_PREC=$p -DFFT_KOKKOS=CUFFT \
    -DPKG_MANYBODY=yes -DPKG_MOLECULE=yes -DPKG_KSPACE=yes -DPKG_RIGID=yes -DPKG_REAXFF=yes \
    -DCMAKE_CXX_COMPILER="$src/lib/kokkos/bin/nvcc_wrapper" > "$log" 2>&1 \
  && nice -n 19 cmake --build "$b" -j "$J" >> "$log" 2>&1 && cp "$b/lmp" "$out/lmp-$p" && echo "sm_$a $p ok" \
  || echo "sm_$a $p FAILED (see $log)"
done; done

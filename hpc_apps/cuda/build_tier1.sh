#!/usr/bin/env bash
# Tier-1 HPC apps (GNU + CUDA only): CloverLeaf, TeaLeaf (UoB-HPC, CUDA model), XSBench, RSBench (CUDA event mode).
# One build per GPU arch so each GPU runs its own native code. CPU only, low priority; never touches a GPU.
# Usage: build_tier1.sh APPS_ROOT [CUDA_ROOT] [ARCHS]     e.g. build_tier1.sh ~/gpu-apps /usr/local/cuda-13.3 "100 103"
# Sources are expected in APPS_ROOT/src (cloned by fetch_tier1.sh); binaries go to APPS_ROOT/build/sm_<arch>/.
set -euo pipefail
root=$1; cuda=${2:-/usr/local/cuda-13.3}; archs=${3:-"100 103"}
export PATH=$cuda/bin:$PATH CUDACXX=$cuda/bin/nvcc
J=${J:-16}; src=$root/src
for a in $archs; do
  out=$root/build/sm_$a; mkdir -p "$out"; log=$out/build.log; : > "$log"
  echo "== sm_$a -> $out"
  for app in cloverleaf tealeaf; do
    b=$out/$app-cmake
    nice -n 19 cmake -S "$src/$app" -B "$b" -DMODEL=cuda -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=sm_$a \
      -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" >> "$log" 2>&1
    nice -n 19 cmake --build "$b" -j "$J" >> "$log" 2>&1 && exe=$(find "$b" -maxdepth 1 -type f -executable -name "*cuda*" | head -1) \
      && cp "$exe" "$out/$app" && echo "  $app ok" || echo "  $app FAILED (see $log)"
  done
  for app in XSBench RSBench; do
    b=$out/$app-make; rm -rf "$b"; cp -r "$src/$app/cuda" "$b"
    sed -i 's/-std=c++14/-std=c++17/' "$b/Makefile"   # CUDA 13 CCCL needs C++17 (upstream Makefiles say c++14)
    nice -n 19 make -C "$b" -j "$J" SM_VERSION=$a >> "$log" 2>&1 && cp "$b/$(sed -n "s/^program *= *//p" "$b/Makefile")" "$out/$app" \
      && echo "  $app ok" || echo "  $app FAILED (see $log)"
  done
done

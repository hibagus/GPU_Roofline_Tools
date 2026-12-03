#!/bin/bash
# Batch 5: ILP96 SV on master B8: which same-r%16 pair costs the extra cycle per iteration? (swaps keep a bijection)
# Rename recipes (documentation): zb/ holds the original zebins (not included), ren.py is tools/ren.py.
set -e; R="python3 tools/ren.py"; mkdir -p ren/b5
mk() { local z=$1 kn=$2 n=$3; shift 3; $R $z $kn ren/b5/$n.bin "$@" > /dev/null; echo -n "$n "; }
K=h_half_sg32_ilp96_SV; Z=zb2/variants2_B8.bin
mk $Z $K i96SV_B8_none
mk $Z $K i96SV_B8_m99 99:117          # chain/s pair at mad 95 removed (r99 -> r117, r%16 5)
mk $Z $K i96SV_B8_m35 35:117          # chain/s pair at mad 75 removed
mk $Z $K i96SV_B8_m36 36:117          # chain/c pair at mad 76 removed
mk $Z $K i96SV_B8_s99_101 99:101 101:99   # chain/s pair moved from mad 95 to mad 96 (last before cmp)
mk $Z $K i96SV_B8_s25_99 25:99 99:25      # chain/s pair moved to mad 1 (first after the add)
mk zb2/variants2_B5.bin $K i96SV_B5_none
echo

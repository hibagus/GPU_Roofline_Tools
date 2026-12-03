#!/bin/bash
# Batch 6: ILP64 float SIMD16 SV on master B8: chain/s pairs vs chain/c pairs
# Rename recipes (documentation): zb/ holds the original zebins (not included), ren.py is tools/ren.py.
set -e; R="python3 tools/ren.py"; mkdir -p ren/b6
mk() { local z=$1 kn=$2 n=$3; shift 3; $R $z $kn ren/b6/$n.bin "$@" > /dev/null; echo -n "$n "; }
K=h_float_sg16_ilp64_SV; Z=zb2/variants2_B8.bin
mk $Z $K i64_B8_none
mk $Z $K i64_B8_nopair 115:17 98:36 83:37 82:49 99:52 114:53
mk $Z $K i64_B8_noS 115:17 83:37 99:52      # remove the three chain/s (r3.2) pairs only
mk $Z $K i64_B8_noC 98:36 82:49 114:53      # remove the three chain/c (r34) pairs only
mk zb2/variants2_B5.bin $K i64_B5_none
echo

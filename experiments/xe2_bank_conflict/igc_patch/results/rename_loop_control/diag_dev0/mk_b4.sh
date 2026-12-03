#!/bin/bash
# Batch 4: ILP96 SV/VS on master: is the 1-cycle loss tied to c's bank? (B8 c=r100 even; B5 c=r1 odd)
# Rename recipes (documentation): zb/ holds the original zebins (not included), ren.py is tools/ren.py.
set -e; R="python3 tools/ren.py"; mkdir -p ren/b4
mk() { local z=$1 kn=$2 n=$3; shift 3; $R $z $kn ren/b4/$n.bin "$@" > /dev/null; echo -n "$n "; }
for k in SV VS; do K=h_half_sg32_ilp96_$k
  mk zb2/variants2_B5.bin $K i96${k}_B5_none; mk zb2/variants2_B8.bin $K i96${k}_B8_none
  mk zb2/variants2_B8.bin $K i96${k}_B8_c117 100:117          # c to the only free GRF (odd, r%16=5)
  mk zb2/variants2_B8.bin $K i96${k}_B8_sw100_101 100:101 101:100   # swap c with an odd chain register
  mk zb2/variants2_B8.bin $K i96${k}_B8_sw100_25 100:25 25:100      # swap c with the first chain (odd, r%16=9)
done
echo

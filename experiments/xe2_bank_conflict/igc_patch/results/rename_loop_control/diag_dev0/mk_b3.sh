#!/bin/bash
# Batch 3: ILP2 (FMA2 FP16 SIMD32 two chains), fma2 (ILP8 SV), variants2 ILP96 SV/VS, ILP64 float SV. Renames of B5/B8.
# Rename recipes (documentation): zb/ holds the original zebins (not included), ren.py is tools/ren.py.
set -e; R="python3 tools/ren.py"; mkdir -p ren/b3
CO="2.8:47.8 2.9:47.9 2.10:47.10 2.11:47.11"
mk() { local z=$1 kn=$2 n=$3; shift 3; $R $z $kn ren/b3/$n.bin "$@" > /dev/null; echo -n "$n "; }
# ILP2: B5 c=r21(o) chains r12(e) r13(o) s=r3.4 cnt=r2.10; B8 c=r22(e)
for b in B5 B8; do mk zb/ilp2k_$b.bin fma2 ilp2_${b}_none; mk zb/ilp2k_$b.bin fma2 ilp2_${b}_ctrO $CO; done
mk zb/ilp2k_B5.bin fma2 ilp2_B5_chE 13:40            # B5 with the odd chain moved to even: fix (c) layout
mk zb/ilp2k_B8.bin fma2 ilp2_B8_cO37 22:37           # c odd (3-odd mad remains: r37 r13 r3)
mk zb/ilp2k_B8.bin fma2 ilp2_B8_cO37_chE 22:37 13:40 # fix (c) layout from B8
# fma2 (ILP8 SV): B8 same-r%16 pairs r35~r3 and r42~r26
mk zb2/fma2_B8.bin fma2 fma2_B8_none; mk zb2/fma2_B5.bin fma2 fma2_B5_none
mk zb2/fma2_B8.bin fma2 fma2_B8_fix35 35:85; mk zb2/fma2_B8.bin fma2 fma2_B8_fix42 42:91; mk zb2/fma2_B8.bin fma2 fma2_B8_fix2 35:85 42:91
# ILP96 SV/VS: B8 cnt r2.8 (e) cmp src1 r3.3 (o); B5 cnt r3.0, lim r3.3 (one GRF)
for k in SV VS; do K=h_half_sg32_ilp96_$k
  mk zb2/variants2_B5.bin $K i96${k}_B5_none; mk zb2/variants2_B8.bin $K i96${k}_B8_none
  FORCE_SUB=1 mk zb2/variants2_B8.bin $K i96${k}_B8_ctrR3 2.8:3.0      # counter into r3 (as in B5): cmp reads one GRF
  mk zb2/variants2_B8.bin $K i96${k}_B8_ctr117 2.8:117.0   # counter in another odd GRF: cmp reads two GRFs, one bank
  mk zb2/variants2_B5.bin $K i96${k}_B5_ctr114 3.0:114.0/d,ud   # counter in an even GRF: cmp reads two GRFs, two banks
  mk zb2/variants2_B5.bin $K i96${k}_B5_ctr113 3.0:113.0/d,ud   # counter in another odd GRF
done
# ILP64 float SIMD16 SV: remove the six same-r%16 pairs (chain vs c or s) in B8 and in B5
K=h_float_sg16_ilp64_SV
mk zb2/variants2_B5.bin $K i64_B5_none; mk zb2/variants2_B8.bin $K i64_B8_none
mk zb2/variants2_B8.bin $K i64_B8_nopair 115:17 98:36 83:37 82:49 99:52 114:53
mk zb2/variants2_B5.bin $K i64_B5_nopair 50:37 66:49 82:53 98:65 114:69 34:81
echo

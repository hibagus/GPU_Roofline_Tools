#!/bin/bash
# Batch 2 of single-chain renames on the B8 binary (c=r22 e/b3, chain=r12 e/b6, s=r3.4 o/b1, cnt=r2.10, lim=r2.9 e/b1).
# Targets avoid same-r%16 pairs inside a mad: c37 (o,b2), s56 (e,b4), s57 (o,b4), ch39 (o,b3), ch13 (o,b6), r47 (o,b7).
# Rename recipes (documentation): zb/ holds the original zebins (not included), ren.py is tools/ren.py.
set -e; R="python3 tools/ren.py"; mkdir -p ren/ilp1b
CO="2.8:47.8 2.9:47.9 2.10:47.10 2.11:47.11"
mk() { n=$1; shift; $R zb/ilp1k_B8.bin fma2 ren/ilp1b/$n.bin "$@" > /dev/null; echo $n; }
for c in 22 37; do for ctr in E O; do for s in 3 56 57; do
  m=""; [ $c = 37 ] && m="22:37"; [ $ctr = O ] && m="$m $CO"; [ $s != 3 ] && m="$m 3:$s"
  mk c${c}_ctr${ctr}_s${s} $m
done; done; done
for ctr in E O; do for ch in 39 13; do m="12:$ch"; [ $ctr = O ] && m="$m $CO"; mk c22_ctr${ctr}_s3_ch$ch $m; done; done
for ctr in E O; do for ch in 39; do m="22:37 3:56 12:$ch"; [ $ctr = O ] && m="$m $CO"; mk c37_ctr${ctr}_s56_ch$ch $m; done; done
for c in 22 37; do for cnt in E O; do for lim in E O; do
  m=""; [ $c = 37 ] && m="22:37"; [ $cnt = O ] && m="$m 2.10:47.10"; [ $lim = O ] && m="$m 2.9:47.9"
  mk c${c}_cnt${cnt}_lim${lim} $m
done; done; done

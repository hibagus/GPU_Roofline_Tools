#!/bin/bash
# IGA whole-kernel renames of the single-chain kernel (ilp1k, kernel name fma2). B5: c=r21 chain=r12 s=r3.4 ctr=r2.10 lim=r2.9.
# B8: c=r22, otherwise the same. Free GRFs in both: r34..r126.
# Rename recipes (documentation): zb/ holds the original zebins (not included), ren.py is tools/ren.py.
set -e; R="python3 tools/ren.py"; K=fma2
mk() { b=$1; n=$2; shift 2; $R zb/ilp1k_$b.bin $K ren/ilp1/${b}_$n.bin "$@"; }
mkdir -p ren/ilp1
for b in B5 B8; do
  mk $b none
  mk $b ctrO 2.8:47.8 2.9:47.9 2.10:47.10 2.11:47.11   # loop control sub-registers of r2 -> odd r47 (whole-r2 rename hangs the GPU)
  mk $b ctrE 2.8:46.8 2.9:46.9 2.10:46.10 2.11:46.11   # control: -> even r46
  mk $b sE 3:44                   # r3 (s, iters, C pointer) -> even r44
  mk $b sO 3:45                   # control: r3 -> odd r45
  mk $b ctrO_sE 2.8:47.8 2.9:47.9 2.10:47.10 2.11:47.11 3:44
  mk $b cntO 2.10:47.10           # loop counter only (add dst/src, cmp src0) -> odd
  mk $b limO 2.9:47.9             # cmp src1 (limit) only -> odd
  mk $b chainO 12:35              # chain register -> odd
  mk $b chainE 12:36              # control: chain -> even, other bundle
done
mk B8 cO37 22:37; mk B8 cO41 22:41; mk B8 cE36 22:36
mk B5 cE36 21:36; mk B5 cO37 21:37
mk B8 cO37_ctrO 22:37 2.8:47.8 2.9:47.9 2.10:47.10 2.11:47.11
mk B8 cO37_sE 22:37 3:44
mk B8 cO37_ctrO_sE 22:37 2.8:47.8 2.9:47.9 2.10:47.10 2.11:47.11 3:44
mk B5 cE36_ctrO 21:36 2.8:47.8 2.9:47.9 2.10:47.10 2.11:47.11
mk B5 cE36_sE 21:36 3:44
mk B5 cE36_ctrO_sE 21:36 2.8:47.8 2.9:47.9 2.10:47.10 2.11:47.11 3:44

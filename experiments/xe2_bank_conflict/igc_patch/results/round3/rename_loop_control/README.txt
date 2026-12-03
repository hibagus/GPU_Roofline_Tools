IGA register renames behind the loop-control rule (commit 5) and the two small losses of the previous revision.
Base binaries: the previous revision of the series (C2) and master (B5). Only GRF numbers change (same instructions,
SWSB and size). Every variant was checked with distinct per-lane inputs before timing (checksum column). Medians over
5-6 rounds on one Arc Pro B70, 2.8 GHz.

Kernels:
  k_   src/ilp1k.cl   FP16 SIMD32 a = fma(a, s, c), one chain (rate in 32x units)
  i2_  src/ilp2k.cl   the same with two chains
  g1_, g2_            OpenCL copies of GRT FMA2 FP16 SIMD32 ILP1 / ILP2 (src/grtrep.cl)
  f_, v_              ../fma2.cl and variants k_half_sg32_ilp8_SV (8 chains)
  vv_                 SYCL probe half_sg16_ilp16_VV

Variant names: <kernel>_<what><GRF>, with c = loop counter, b = bound, cb = counter and bound, x = the GRT ILP1 copy
register, p42 = the r42 chain value, ctr = counter and bound (sum_b). 3hi / 3mid = other sub-registers of r3.
B5 = master, B8 / C2 = earlier revisions as built.

sum_a_all.txt  counter and bound placement (table in ../../../README.md, "Loop control")
sum_b_all.txt  fma2 SV / ilp8_SV pair (r42 against c in r26), bound and copy-register follow-ups
sum_d/e/f.txt  the SYCL VV kernel

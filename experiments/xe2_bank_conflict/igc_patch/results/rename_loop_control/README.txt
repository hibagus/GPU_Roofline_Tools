ROUND 2 (previous revision of the series, "C2"). "The series" and "patches/" below mean that revision, not the
current patches/. The current series and its results are in ../round3/.

IGA register renames behind the "Loop control" and "Position of a conflict" paragraphs of ../../README.md.
Arc Pro B70, 2.8 GHz, Level Zero. Each variant renames GRFs of one kernel in a compiled zebin (same instructions, SWSB
and size). The series_c1 variants were checked with distinct per-lane inputs (src/runck.cpp; ck_*.txt: ilp1k at 1, 2,
3, 5 and 9 iterations, the GRT copies at 1 iteration; checksum equal to the original). The diag_dev0 and diag_dev1
variants were checked only by the checksums of the timing runs, whose inputs are the same in every lane.
Builds: B5 = stock IGC master cd30112, B8 = earlier single-commit revision of the change (same code as series commit 3
for these kernels), C1 = series commits 1-4 (same code as the full series for these kernels).

diag_dev0/   device 0 (PCI 0000:18:00.0), 4-5 alternating rounds
  mk_*.sh        rename recipes: label, source zebin, register map (ren.py syntax: A:B whole GRF, A.x:B.y sub-register)
  lists/*.txt    label -> runner and binary; logs/*.log raw runs (RUN lines: min/med/max of 3 launches, checksum;
                 FREQS: act_freq every 50 ms); summaries/*.txt = tools/summ.py LOG 1 (raw runner units, see below)
  asm/           disassembly of the original B5/B8 kernels
  BUSY lines     processes holding a GPU render node at the start and end of a log; renderD128 is device 0 (the device
                 under test), renderD129 device 1 (in b4-b6 a GPU_Roofline_Tools run on device 1, not this device)
  ilp1_r1, ilp1b ilp1k.cl (single chain): c, counter (cnt/ctr = r2.8-r2.11), bound (lim), s (r3) and chain moved;
                 occ_* = the original kernels at 1/2/4/8 threads per XVE (work-group size x count)
  b3             ilp2_* (ilp2k.cl, two chains), fma2_* (../../../fma2.cl, same-r%16 pairs removed), i96* (counter moved
                 in the 96-chain kernels), i64* (pairs removed in the FP32 SIMD16 64-chain kernel)
  b4, b5, b6     96-chain kernel: c moved, pairs moved to other positions; 64-chain kernel: chain/c and chain/s pairs
diag_dev1/   device 1 (PCI 0000:ae:00.0), 8 alternating rounds; OpenCL copies of GRT kernels (src/grtrep.cl) and ilp1k
  maps.txt       register map of every label; list_*_run.txt label -> runner/binary; ren_*.log raw; ren_*_summary.txt
                 (tools/ren_summary.py LOG -: delta vs <kernel>_B5 of the same kernel, "-" where that run has none)
  base build of each renamed label: B5: f_B f_D h_B h_E i_B i_D m_H q_C q_D q_F q_I q_J; B8: f_A f_C h_A h_C h_D h_F
                 h_G i_A i_C i_E m_G q_A q_B q_E q_G q_H; m_J = m_G with r1.8 -> r40.8
  q_* FMA2 FP16 SIMD32 ILP2, m_* FMA1 FP16 SIMD16 ILP2, h_* FMA3 FP16 SIMD16 ILP2, f_* FMA2 FP32 SIMD32 ILP16, i_* ilp1k
  (q_A, q_E, q_F use r35, which has the r % 16 of the scalar's r3; q_G, q_I with r37 replace them)
series_c1/   device 0, 5 rounds: C1 binaries with only loop-control registers moved (maps.txt; ilp1k: counter, bound and
  tail-loop counter r3.5-r3.7; GRT copies: counter r3.1, for ILP1 also its copy r2.8); k_* ilp1k, g1_*/g2_* GRT copy
  FMA2 FP16 SIMD32 ILP1/ILP2; ck_*.txt correctness checks; *.asm renamed and original disassembly; ren_summary.txt
  (tools/ren_summary.py ren.log -)

Runner units: runbin (ilp1k) prints 32x the real TFLOP/s (it counts 32 FMAs per iteration, as in fma2.cl); runbin2
prints the real rate for ilp1k and half of it for ilp2k; runvar, rungrt and runbin for fma2.cl print the real rate.
Renaming all of r2 (it also holds per-thread payload) caused device-lost errors; those variants are not in the lists.

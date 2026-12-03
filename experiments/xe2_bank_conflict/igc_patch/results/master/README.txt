ROUND 2 (previous revision of the series, "C2"). "The series" and "patches/" below mean that revision, not the
current patches/. The current series and its results are in ../round3/.

Timings of IGC master cd30112 with and without the change, Arc Pro B70 at 2.8 GHz. Builds (libigc loaded through
LD_LIBRARY_PATH; OpenCL compiled offline by ocloc 26.40, SYCL/GRT JIT-compiled by compute runtime 26.40):
  B5  stock master cd30112
  B8  earlier single-commit revision of the change (not published; its gate also covered non-FP three-source
      instructions; code identical to series commit 3 for the OpenCL kernels)
  C1  series commits 1-4
  C2  the series (commits 1-6)
  C3  alternative not proposed (loop-invariant operand kept in the fixed bank, loop-carried value moved)
The build order changes every round (opencl/rounds.txt: rotated, and reversed in even rounds; jit/rounds.txt: round 2
is round 1 reversed, round 3 a rotation). compare_X_Y.txt: kernels that changed code, moved, or mismatched;
compare_X_Y_all.txt: all kernels. Columns: median over rounds of the per-process median, round
min-max, delta Y vs X, output check, verdict (faster/slower = |delta| > 0.5% and non-overlapping ranges). Made with
tools/compare.py from the raw logs. The output check compares per-kernel checksums; the inputs are the same in every
lane (mostly 1.0 and 0.5), so it catches gross errors only. static_prediction.txt: tools/bcx.py (v1) and
tools/bcx_v2.py predictions for B5, B8, C1, C2 and C3 against measured B5/B8 rates from an earlier timing run of the
same kernels (correlation, mean error and the kernels measured slower in the header).

opencl/  device 0 (PCI 0000:18:00.0), 4 rounds. <build>/ocl.log: 166 OpenCL kernels (fma2.cl, src/fma2_vs.cl,
         src/probe.cl, src/variants*.cl, src/regress.cl); <build>/ilp.log: src/ilp1k.cl (runbin: 32x the real TFLOP/s)
         and 29 kernels of src/grtrep.cl; compile.log: ocloc runs. FREQS = act_freq every 50 ms.
jit/     device 1 (PCI 0000:ae:00.0), 3 rounds. sycl.log: ../../../sycl_probe/fma2probe.cpp (36 kernels plus a warm-up
         row, per-kernel output checksums); grt.log: GPU_Roofline_Tools intel_b70_bench, one process per line of
         grt43.txt (CSV as printed by the bench; the 10th field is GFLOP/s); grtck.log: output checksum of each GRT
         configuration (GRT's own kernel source, one sub-group). LIBIGC lines show the libigc each process mapped.
llama/   llama.cpp SYCL (08dc1ce), Qwen2.5-1.5B quantized with llama-quantize --pure; llama-bench pp512, pp8..pp5, tg128.

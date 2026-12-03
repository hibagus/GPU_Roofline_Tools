ROUND 2 (previous revision of the series, "C2"). "The series" and "patches/" below mean that revision, not the
current patches/. The current series and its results are in ../round3/.

Compile-only checks of the six commits (no GPU). Each commit was built incrementally (Release, GCC 15.2) and installed;
build.txt lists the tree of each commit, the build time and the number of warning/error lines in the build output.
The trees of commits 1-5 are identical to those of patches/; the commit hashes differ because the messages were
edited afterwards. Commit 6 of patches/ differs from the built one only in the test file (LC prefix and its kernel
removed, see test_final.txt), which is not part of libigc.
check_commitN.txt: the 230 OpenCL test kernels compiled by ocloc 26.40 with commit N's libigc, kernel .text compared with
  stock master (B5), with the kill switch -noPreAssignedBankBCR against stock, and against the timed builds C1 (commits
  1-4) and C2 (the series); then the test as it was at that time (MAD/CHECK/LC prefixes, and OPT with the option).
  "N kernels, M differ" counts the SUMMARY row, so M-1 kernels differ.
cmp_states.txt: commit 2 vs commit 3 (only FP16 SIMD16 kernels differ), commit 3 vs B8 (identical), commit 2 vs B8.
clang_format.txt: clang-format-diff (LLVM style) on the visa/ lines changed by each commit; the first line is the version
  of the clang-format used (the one bundled with oneAPI 2026.0, not necessarily the version IGC's CI uses).
test_final.txt: the final test file against stock master and each commit (MAD/CHECK/OPT).
test_stock.txt: the final test against stock master (MAD passes; CHECK fails; the OPT run crashes on the unknown option).

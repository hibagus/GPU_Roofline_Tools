# Proposed IGC patch series for Xe2 three-source GRF read conflicts

Follow-up to https://github.com/intel/intel-graphics-compiler/issues/494 and to the register-swap reproducer in the parent
directory. The series is in `patches/` and applies with `git am` to IGC master cd30112.

Results on BMG (Arc Pro B70), IGC master with and without the series (`results/round3/`):

- **OpenCL:** 76 of 197 timed kernels faster by more than 0.5% (up to +30%), none slower.
- **JIT-compiled SYCL and GRT:** 41 of 96 faster (up to +35%). One is -0.53%, but that kernel switches between two
  speeds in both builds (see Limitations).
- **llama.cpp:** unchanged within noise.
- **Outputs:** OpenCL, GRT and SYCL probe outputs equal to master lane by lane; llama.cpp checked with
  `test-backend-ops` and perplexity.
- **Compile time:** +1.4%.
- **Code outside the scope:** byte-identical to master. The series is limited to floating-point `mad` on BMG in
  128-GRF mode, and `-noPreAssignedBankBCR` turns it off.

## The hardware rule

Setup: Arc Pro B70 (BMG-G31), 2.8 GHz, 128-GRF mode, 8 threads per XVE. Everything below comes from IGA register
renames of compiled kernels: same instructions, SWSB and size, same output checksums.

- **Banks and bundles.** bank = r % 2 and bundle = (r % 16) / 2, which is IGC's Xe2 `get_bank`/`get_bundle` for 128 GRFs.
- **The conflict.** A three-source FPU instruction loses about one issue cycle per read pass when the distinct GRFs it
  reads contain:
  1. two GRFs with equal r % 16 (same bank and bundle), for any two sources including src0/src2; or
  2. three GRFs in one bank. This is the case in issue 494.
- **What does not count:** two GRFs in one bank but in different bundles; the destination; for FP16 SIMD16 operands
  (half a GRF), the sub-register offset.
- **Compressed FP32 SIMD32 (2-GRF operands).** Pass 1 reads GRF n of every source plus a broadcast scalar; pass 2 reads
  n+1 of the 2-GRF sources only. The rule applies per pass.
- **Read suppression.** It hides a conflict only inside a run of three-source instructions from one thread.
  Loop-invariant operands are read again after a thread switch, after any other instruction (the loop's add/cmp/jmpi),
  and at the back edge. Costs measured: about 1 cycle per pass for a conflict that suppression does not cover; for a
  conflict among suppressed operands only, about 0.31 cycles per `mad` for FP16 SIMD32 (the 0.28 in issue 494), about
  1.8 cycles per suppression break for compressed FP32, and for FP16 SIMD16 about 1 cycle at the first `mad` after a
  dependency wait and 0.05-0.25 later in the burst.

Examples (`results/rename/`, renames only):

| kernel | operand placement | TFLOP/s |
|---|---|---|
| FP16 SIMD16 ILP4, scalar in r4 | vector operand in r52, r100 or r116 (= r4 mod 16) | 16.61 |
| same | vector operand in r54, r56, r60 (same bank, other bundle), r53 or r61 | 22.90 |
| FP32 SIMD32 ILP8, scalar r3.4 | vector src0 in r35 or r99 (= r3 mod 16) | 20.67 / 20.68 |
| same | vector src0 in r97, r98 or r100 | 22.93 |

Three more effects matter for RA:

- **Loop control in latency-bound loops** (one or two dependent chains, several threads per XVE). The loop runs
  slower when its counter (or a copy of it) sits in a GRF that
  - is in the bank of the vector operand that every `mad` reads (about 21%), or
  - has the r % 16 of the scalar operand (r3 for OpenCL kernel arguments) that every `mad` reads (about 21%, and 23%
    with the bound in the same GRF).

  The bound alone costs about 5%, and only at the exact r % 16 of the scalar or of the vector operand.

  Single-chain FP16 SIMD32 `a = fma(a, s, c)` with `s` in r3 and `c` in r22 (even), renames of the earlier revision's
  binary (`results/round3/rename_loop_control/`, rate in 32x units; without the series 750.6):

  | counter | bound | rate | vs. without the series |
  |---|---|---|---|
  | r3.6, r3.8, r3.12, r19, r35, r51 (r % 16 = 3, the slot of s) | same GRF | 579.0-579.2 | -22.9% |
  | r35, or the upper half of r3 | r47 | 594.6 | -20.8% |
  | r38 (r % 16 = 6, the slot of c) | same GRF | 579.3 | -22.8% |
  | r34, r36, r46 (even, the bank of c) | same GRF | 593.7 | -20.9% |
  | r13, r33, r37, r39, r47 (odd, r % 16 != 3) | same GRF | 750.4-750.8 | 0% |
  | r47 | r3.5 or r35 (slot of s) / r38 (slot of c) | 709.5-710.4 | -5.4 to -5.5% |
  | r47 | r46 (bank of c, other slot) | 751.0 | 0% |

  - Being in the same GRF as `s` is not the condition; the r % 16 is. The IGC bundle alone does not matter.
  - The loss grows with occupancy: 0%, -1.4%, -4.5% and -20.4% at 1, 2, 4 and 8 threads per XVE (an earlier build of
    the change against master, rows `occ_*` of `results/rename_loop_control/diag_dev0/summaries/ilp1b.txt`), so it is
    contention between threads, not latency.
  - With two chains the same placements cost up to 14%. With the counter in an odd GRF outside the slot of `s`, the
    loop runs 4-5% faster than without the series.
  - In throughput-bound loops (ILP 8 to 96) the counter's GRF changed nothing.
- **Position of a conflict in throughput-bound loops.** A same-r%16 pair costs about one cycle per iteration only where
  read suppression is broken, i.e. within about two `mad`s of the loop `add`/`cmp`. FP16 SIMD32, 96 chains: removing the
  one pair at `mad` 95 gives 45.40 -> 45.82; moving it to `mad` 96 gives 45.79 and to `mad` 1 45.36; pairs at `mad`s
  75/76 cost nothing. The stock allocation of that kernel has 48 `mad`s with three GRFs in one bank and still runs at
  peak, so neither conflict count predicts it.
- **Slow bimodal mode.** FP16 SIMD16 loops at ILP 8 or more with no conflict at all can fall into a slow, bimodal mode
  (17-21 TF). We have no explanation, so we do not use ILP 8+ deltas of that family as evidence (17 of the 76 gains in
  `results/round3/`). Some lower-ILP FP16 SIMD16 kernels also vary widely between rounds (GRT copies FMA3 ILP2/ILP4,
  FMA2 ILP2).

## Root cause

In `BankConflictPass::setupBankConflictsforMad` (visa/GraphColor.cpp):
1. A source whose declare is already bound to a GRF (e.g. a payload scalar in r3.4) gets a bank hint that RA cannot
   honor, and the other sources are placed relative to that hint instead of the scalar's real bank. Whether the vector
   ends up next to the scalar depends on visiting order (r30 vs r21 in issue 494).
2. Only the src0-src1 and src1-src2 bundle pairs are registered; the vector-scalar conflicts measured are src0/src2.
3. Declares smaller than one GRF (FP16 SIMD16 values) are placed by `PhyRegsLocalRA::findFreeSingleReg`, which ignores
   occupied bundles.
4. Reporting only: `G4_BB::emitBankConflictXe` drops operands repeated from the previous instruction, so
   `//.BankConflicts` does not show these conflicts. The series does not change this.
5. Nothing keeps the scalars that control a loop away from the banks and slots of the GRFs its `mad`s read.

## The patch series (`patches/`)

Six commits on IGC master cd30112. Each one builds without warnings and is clang-format clean (`results/round3/series/`).

Everything is active only when `IR_Builder::doPreAssignedBankBCR()` holds:
- Xe2 in 128-GRF mode;
- non-dpas bundle conflict reduction (`-enableBundleCR` bit 1, which IGC sets for OpenCL kernels only);
- the product is BMG (IGC turns it off for other Xe2 products);
- `-noPreAssignedBankBCR` is not given.

1. **Add the Xe2 mad bank gate and fix the mad alias offset.** Adds the option and the gate. In
   `setupBankConflictsforMad`, the left bound is already relative to the top declare and is no longer offset twice.
2. **Steer Xe2 mad operands away from pre-assigned GRF banks.**
   - A pre-assigned source uses its GRF's bank and gets no hint.
   - A src0/src2 bundle pair is added next to it.
   - Cross-block sources are visited first, most referenced first. The first gets the opposite bank, and a second
     one of at least a GRF gets the fixed bank.
3. **Check occupied bundles for sub-GRF declares in Xe2 local RA.** Applies to declares of at least half a GRF, and
   only to the bundle pairs of `mad`s that read a pre-assigned GRF.
4. **Avoid the bank-bundle slot of fixed and invariant GRFs in Xe2 RA.** Exact r % 16 pairs with every pre-assigned GRF
   a `mad` reads and with its most-referenced cross-block source (normally the loop invariant). They are honored in
   local RA when the bundle pairs are dropped, and tried first in graph coloring.
5. **Keep Xe2 loop control scalars away from mad operand banks.** In a block that ends in the loop's back edge or
   exit branch, the counter, a copy of it and the bound avoid the r % 16 slots of the pre-assigned GRFs the loop's
   `mad`s read. When the invariant GRFs are all in one bank, they also avoid that bank. This is stricter than needed
   for the bound. Local RA honors the slots; graph coloring uses a bank hint only.
6. **Add ocloc test** `perf/xe2-three-src-bank-conflict.cl` with MAD, CHECK, INV, LC and OPT prefixes. CHECK, INV
   and LC fail on master, and ocloc fails on the unknown option (OPT) there.

With commits 2-4 alone, the counter of the single-chain loop above lands in the bank of `c`, which renames show
costs about 21%; commit 5 keeps it out. The timed build (`C4b` in the result files) has the code of commit 5; see `results/round3/series/` for
how the final commits relate to it.

## Results (`results/round3/`)

Arc Pro B70 at 2.8 GHz (clock sampled every 50 ms), TFLOP/s, medians over rounds. The build order changed every round.
"Faster/slower" means more than 0.5% with non-overlapping ranges. `B5` is master, `C4b` the series.

| Set | Kernels | Code changed | Faster | Slower |
|---|---|---|---|---|
| OpenCL microbenchmarks + OpenCL versions of GRT loops (device 0, 6 rounds; `dev0/`) | 197 | 133 | 76 | 0 |
| SYCL probe + GRT vector suite, JIT (device 1, 3 rounds, SYCL 6; `dev1/`) | 96 | 55 of 60 GRT | 41 | 1 |
| llama.cpp SYCL, Qwen2.5-1.5B q3_K/q6_K/iq3_s/iq4_xs/q1_0: pp512, pp8-pp5, tg128 (3 rounds; `dev1/llama_*`) | 30 tests | - | 0 | 0 |

`dev0/extra_summary.txt` has 23 more GRT copies (12 faster, 0 slower) and `dev0/retime_summary.txt` an 8-round
retime of the kernels closest to the threshold.

| Kernel | master | series | change |
|---|---|---|---|
| FP16 SIMD32 `a = fma(a, c, s)`, 8 chains (`src/fma2_vs.cl`, VS form) | 43.51 | 45.87 | +5.4% |
| FP16 SIMD32 `a = fma(a, s, c)`, 8 chains (`../fma2.cl`, already at peak) | 45.87 | 45.87 | 0.0% |
| FP16 SIMD32 ILP8 / ILP16 SV, scalar in r4 (`probe`) | 35.21 / 37.63 | 45.87 / 45.87 | +30.3% / +21.9% |
| FP32 SIMD16 ILP4 SV (`probe`) | 16.04 | 19.68 | +22.7% |
| FP32 SIMD32 ILP4 VS (`variants`) | 19.28 | 22.93 | +18.9% |
| FP32 SIMD16 96 chains SV / VS (`variants2`) | 21.80 / 21.17 | 22.93 / 22.93 | +5.2% / +8.3% |
| Horner, 8 scalar coefficients, FP32 (`regress`) | 21.07 | 22.69 | +7.7% |
| FP16 SIMD32 `a = fma(a, s, c)`, 1 / 2 chains (`src/ilp1k.cl`, `src/ilp2k.cl`; 32x rate units) | 750.9 / 526.8 | 750.5 / 548.4 | -0.05% / +4.1% |
| SYCL probe FP16 SIMD32 ILP8 / ILP16 VS (JIT; some clock samples below 2.8 GHz, `freq!`) | 41.82 / 43.11 | 45.84 / 45.85 | +9.6% / +6.4% |
| GRT FMA2 FP16 SIMD32 ILP2 / ILP4 / ILP8 (JIT) | 31.71 / 36.52 / 40.56 | 33.47 / 42.10 / 45.68 | +5.6% / +15.3% / +12.6% |
| GRT FMA2 FP32 SIMD32 ILP1 / FP32 SIMD16 ILP1 (JIT) | 15.25 / 9.24 | 20.54 / 11.65 | +34.6% / +26.0% |

### Output checks

- **OpenCL** (`dev0/perlane/`, runner `runck2.cpp`; `cmpck.py` expects `ck/B5.txt`, `ck/C4b.txt`
  and `../changed_B5_C4b.txt`): all 154 kernels whose code changes (the
  133 changed timed kernels, 20 more GRT copies and one register-pressure kernel), with distinct inputs per lane, in
  two modes. The 119 with a runtime iteration count ran at 10 counts from 1 to 33, the 35 GRT copies once. Every
  checksum equals master's.
- **GRT and SYCL probe:** per-lane checksums are identical to master (`dev1/perlane_*`).
- **llama.cpp `test-backend-ops`** (SYCL0 against CPU; RMS_NORM, NORM, FLASH_ATTN_EXT, MUL_MAT, MUL_MAT_ID, SCALE,
  ARANGE, SOFT_MAX; raw logs in `dev1/test_backend_ops/`): no test fails in either build.
  - The run with 8 parallel jobs (`B5.log`, `C4b.log`) stops at a FLASH_ATTN_EXT case in both builds, so the two sets
    of FLASH_ATTN_EXT lines differ a little. `B5.log` (master) ends with an IGC internal compiler error while oneDNN builds an
    OpenCL kernel (`CL_BUILD_PROGRAM_FAILURE`, the only `FAIL` string); `C4b.log` ends without a message at another
    FLASH_ATTN_EXT case.
  - Run one test at a time (`fa_*.log`), FLASH_ATTN_EXT gives 4256 identical results in both builds, and then both
    builds abort at the same test (hsk=576, hsv=512, sinks=1). That abort is in llama.cpp or the driver, not in this
    series.
- **Perplexity** after 4 chunks is within 1.2e-4 (relative) of master (`dev1/llama_perplexity.txt`); two master runs
  (`results/master/llama/perplexity.txt` and this one) differ by 0.7e-4 there. Over chunks 1-4: up to 1.7e-4, and up
  to 1.6e-4 between the two master runs.

### Compile-only checks and LIT

| Check | Result |
|---|---|
| check-ocloc (pinned to the installed build) | 411 pass / 10 fail; master 410 / 10 (same 10: 9 SPIR-V extension tests need a newer translator, 1 libclang-override); the new test passes |
| check-igc / check-vc / check-interfaces | 1645 / 900 / 37 pass, same as master |
| Assert build with `-verifyra` (`A5` = master, `AC4b` = the series): 683 compile jobs (`compile/cmpverify_B5_C4b.txt`) and the 954 llama.cpp kernels, 18 module jobs and 382 split jobs (`llama_corpus/verify_*`) | same as master job by job |
| Spill/fill, GRF count | unchanged for every kernel (`compile/cmpstats_B5_C4b.txt`, `llama_corpus/cmpstats_B5_C4b.txt`) |
| Instruction count | unchanged in the 1025-kernel corpus; in the llama.cpp kernels, `flash_attn_tile` has +1 instruction in one kernel and +1 sync in two |
| Compile time (interleaved, 11 repetitions) | +1.4% geomean; no job of 0.2 s or more grows by more than 5% (`compile/compile_time_*`) |
| `-noPreAssignedBankBCR`; LNL, PVC, MTL, PTL, CRI, DG2 (jobs that compile in both builds); BMG 256-GRF mode | byte-identical to master (`byte_identity/`) |
| BMG 128-GRF, kernels without a floating-point `mad` (integer, dp4a) | byte-identical to master (`byte_identity/bmg_*`) |

Two side effects in the dumps:
- The static `//.BankConflicts` count of the corpus goes from 3405 to 3228 (71 kernels down, 10 up by 1-2); in the
  llama.cpp kernels from 12195 to 12205 (13 up, 11 down).
- 27 kernels finish RA with an earlier method than on master (20 local first-fit to local round-robin, 5 graph
  coloring to hybrid, 2 graph coloring to local round-robin), with the same spill and GRF count.

## Limitations

- **GRT FMA2 FP16 SIMD32 ILP1 (JIT):** -0.53% in 3 rounds. It switches between two speeds in both builds. An earlier
  revision with the same code for this kernel measured -0.87% over 3 rounds and +2.2% over 9 rounds, with overlapping
  ranges (not packaged). Its OpenCL version is +3.6%.
- **Reproducible but under the threshold:** OpenCL `k_float_sg16_ilp4_SS` (variants) -0.48% (the same value in every
  round in both builds), `lid_mad` -0.22%, and GRT FMA1 FP16 SIMD16 ILP8 (JIT) -0.33% (the bimodal family).
- **Median beyond the threshold, overlapping ranges:** the OpenCL copy `g_fma2_float_sg32_ilp1` -1.13%, with the clock
  below 2.8 GHz in 4 of 6 rounds; +0.02% in the 8-round retime.
- **Coverage:** measured on one GPU model (two B70 cards) at 2.8 GHz, 128-GRF mode, floating-point `mad` only. The
  series was timed at 8 threads per XVE only. LNL and other Xe2 products and 256-GRF mode are turned off because they
  were not measured.
- **Other vISA clients:** IGC turns the option off for non-BMG Xe2 products on its OpenCL path. Other vISA clients that
  enable non-dpas bundle conflict reduction on Xe2 would get the steering.
- **Pre-existing `-verifyra` stops:** jobs that stop on an assertion or RA verification error that master has too
  (64 of the 683 corpus jobs, 4 of the 18 llama.cpp module jobs) are not verified past that point. This leaves 18 of
  the 231 changed corpus kernels (GRT jobs grt.11 and grt.13) and six of the 35 changed llama.cpp kernels unverified.
- **Alias-offset fix:** covers `setupBankConflictsforMad` only; seven other sites keep the old expression.
- **`//.BankConflicts`** still under-reports these conflicts. Non-OpenCL shaders (`-enableBundleCR 1`) are unchanged.
- **Untested loop shape:** in VS-form loops a src0 scalar puts the invariants in both banks, so only the slot rule
  applies to the counter. Latency-bound loops of that form were not measured.
- **OpenCL copies vs. JIT:** the GRT OpenCL copies (`src/grtrep.cl`) are compiled from separate OpenCL source and do
  not always get the same code as GRT's JIT build.

## Files

- `patches/`: the series (`git am` on IGC master cd30112), with `SHA256SUMS`.
- `src/`: kernels and Level Zero runners: `probe.cl` (96-kernel matrix), `variants*.cl`, `regress.cl`, `fma2_vs.cl`,
  `ilp1k.cl` (single chain), `ilp2k.cl` (two chains), `grtrep.cl` (OpenCL copies of the GRT vector FMA kernels),
  `runprobe.cpp`, `runvar.cpp`, `runreg.cpp`, `rungrt.cpp`, `runbin2.cpp` and `runck.cpp` (per-lane correctness check).
- `results/round3/`: the current series against master:
  - `dev0/`: OpenCL timings on device 0 (`cmp_B5_C4b.txt`) and the OpenCL per-lane check;
  - `dev1/`: JIT timings on device 1, llama.cpp, test-backend-ops and per-lane checks;
  - `compile/`, `llama_corpus/`: `-verifyra`, statistics and compile time;
  - `byte_identity/`: the kill switch, other products, 256-GRF mode and kernels without a floating-point `mad`;
  - `rename_loop_control/`: the renames behind the loop-control rule;
  - `series/`: the per-commit build check.
- `results/rename/`: the renames behind the hardware rule.
- `results/master/`, `results/rename_loop_control/`, `results/compile_series/`: the previous revision of the series
  (round 2), kept for reference.
- `results/earlier_revision/`: the first revision on IGC v2.42.6, kept for reference.
- `tools/`: `ren.py` (IGA register renames of one kernel in a zebin; needs `iga64` and `../zebin.py`), `regdiff.py`,
  `summ.py`, `ren_summary.py`, `compare.py` (the comparison tables), `bcx.py` / `bcx_v2.py` (static counters),
  `summarize_gpu.py`.

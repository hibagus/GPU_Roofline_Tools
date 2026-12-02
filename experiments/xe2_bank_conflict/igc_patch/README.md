# Proposed IGC patch for Xe2 three-source GRF read conflicts

Follow-up to https://github.com/intel/intel-graphics-compiler/issues/494 and to the register-swap reproducer in the parent
directory. The runtime JIT used for every measurement here, and the base of the patch, is IGC v2.42.6 (c4270ed).

**Refined rule**

Setup: Arc Pro B70, 2.8 GHz, 128-GRF mode, 8 threads per XVE.

We measured again using only IGA register renames: same instructions, SWSB and size, identical outputs. This covered several hundred variants of FP16 and FP32, SIMD16 and SIMD32 `mad` loops, with scalar kernel-argument and loop-invariant vector operands.

- **Banks and bundles.** bank = r % 2 and bundle = (r % 16) / 2, which is IGC's Xe2 `get_bank`/`get_bundle` for 128 GRFs.
- **The conflict.** A three-source FPU instruction loses about one issue cycle per read pass when the distinct GRFs it reads contain:
  1. two GRFs with equal r % 16 (same bank and bundle), for any two sources including src0/src2; or
  2. three GRFs in one bank. This is the case in issue 494.
- **What does not count:**
  - Two GRFs in one bank but in different bundles are free.
  - The destination does not count.
  - For FP16 SIMD16 operands (half a GRF), only the GRF counts, not the sub-register offset.
- **Compressed FP32 SIMD32 (2-GRF operands).** It reads in two passes:
  - pass 1 reads GRF n of every source, plus a broadcast scalar;
  - pass 2 reads n+1 of the 2-GRF sources only.
  
  The rule applies per pass.
- **Read suppression.** It hides a conflict only inside a run of three-source instructions from one thread. Loop-invariant operands are read again after a thread switch, after any other instruction (the loop's add/cmp/jmpi), and at the back edge. Costs we measured:
  - A conflict that suppression does not cover: about 1 cycle per pass.
  - A conflict among suppressed operands only:
    - about 0.31 cycles per `mad` for FP16 SIMD32 (the 0.28 in issue 494);
    - about 1.8 cycles per suppression break for compressed FP32;
    - for FP16 SIMD16, about 1 cycle at the first `mad` after a dependency wait, and 0.05-0.25 later in the burst.

Examples (register renames only):

| kernel | operand placement | TFLOP/s |
|---|---|---|
| FP16 SIMD16 ILP4, scalar in r4 | vector operand in r52, r100 or r116 (= r4 mod 16) | 16.61 |
| same | vector operand in r54, r56, r60 (same bank, other bundle), r53 or r61 | 22.90 |
| FP32 SIMD32 ILP8, scalar r3.4 | vector src0 in r35 or r99 (= r3 mod 16) | 20.67 / 20.68 |
| same | vector src0 in r97, r98 or r100 | 22.93 |
| FP32 SIMD32 ILP8, scalar r3.4 | 0 / 1 / 2 chain values in the vector's bundle | 22.92 / 22.24 / 21.5 |

Two more effects matter for RA:
- **Loop counter bank.** When every loop-carried `mad` GRF is in the bank of the GRF written by the loop counter's `add`, the add and cmp lose co-issue:
  - +2.85 cycles per iteration in FP16 SIMD16 loops;
  - 19% slower in a short latency-bound FP32 loop, `acc = fma(x, s, acc); x = fma(x, acc, s)`.
  
  Moving either value to the other bank restores the speed.
- **Slow bimodal mode.** FP16 SIMD16 loops at ILP 8 or more with no conflict at all can fall into a slow, bimodal mode (17-21 TF). We have no explanation, so we do not use ILP 8+ deltas of that family as evidence.

**Root cause**

In `BankConflictPass::setupBankConflictsforMad` (visa/GraphColor.cpp):
1. **Bank hints on pre-assigned sources.** Every source declare gets a bank hint, and the other sources get banks relative to it.
   - A source whose declare is already bound to a GRF also gets a hint, which RA cannot honor. An example is a payload scalar such as r3.4.
   - The loop-invariant vector is then placed relative to that hint instead of the scalar's real bank.
   - So whether the vector ends up next to the scalar depends on visiting order: r30 vs r21 in issue 494.
2. **Missing src0/src2 pair.** Only src0-src1 and src1-src2 bundle pairs are registered. The vector-vs-scalar conflicts we measured are src0/src2 pairs.
3. **Sub-GRF declares.** Declares smaller than one GRF, such as FP16 SIMD16 values, are placed by `PhyRegsLocalRA::findFreeSingleReg`, which ignores the occupied bundles.
4. **Reporting only.** `G4_BB::emitBankConflictXe` drops operands repeated from the previous instruction, so `//.BankConflicts` does not show these conflicts. The patch does not change this.

**Proposed patch**

The patch is `xe2_bank.patch` in this directory.
- It is against v2.42.6 (c4270ed) and also applies to master dbb137d with line offsets.
- 6 files, +176/−14.

What it changes:
- **`HWCaps.inc`.** Adds `hasThreeSrcSameBankConflict()` (Xe2) and `doPreAssignedBankBCR()`. The latter is true when all three hold:
  - the platform is Xe2;
  - the new kill switch `-noPreAssignedBankBCR` is not given;
  - non-DPAS bundle conflict reduction is on (`-enableBundleCR` bit 1), which the new code relies on.
  
  When it is false, the output is the stock output. That covers other platforms, Xe2 builds with `-enableBundleCR 1` (the default outside OpenCL), and the kill switch.
- **`setupBankConflictsforMad`:**
  - A source whose top declare is already bound to a GRF uses the bank of that GRF and never gets a hint. A broadcast scalar next to 2-GRF sources is kept, since it is read with their first GRF.
  - A src0/src2 bundle pair is registered when one of the two is pre-assigned.
  - The other sources are visited cross-block first, most referenced first:
    - the first gets the bank opposite to the fixed one; in a loop this is usually the invariant vector;
    - a second cross-block value of at least one GRF gets the fixed bank, so two loop-carried values do not end up in one bank.
  - The alias offset is no longer added twice to the operand's row offset.
- **`LocalRA.cpp`.** A declare of at least half a GRF first tries GRFs outside the occupied bundles, then falls back to the old search. A one-row partner of such a declare blocks only its own bundle.

Excerpt:
```cpp
// visa/HWCaps.inc
bool doPreAssignedBankBCR() const {
  return hasThreeSrcSameBankConflict() && getOption(vISA_PreAssignedBankBCR) &&
         doBundleCRForNonDpas();
}

// visa/GraphColor.cpp
int BankConflictPass::getPreAssignedGRF(G4_Operand *src,
                                        G4_Declare *topDcl) const {
  if (!topDcl)
    return -1;
  G4_RegVar *var = topDcl->getRegVar();
  if (!var->isPhyRegAssigned() || !var->getPhyReg()->isGreg())
    return -1;
  return (topDcl->getGRFOffsetFromR0() + src->getLeftBound()) /
         gra.kernel.numEltPerGRF<Type_UB>();
}
...
    // src0/src2 pair when one side is already bound to a GRF
    for (int i = 0; i < 3; i += 2) {
      const int j = 2 - i;
      if (fixedGRF[i] >= 0 && fixedGRF[j] < 0 && dcls[j]) {
        const int fixedRow =
            fixedGRF[i] -
            (int)dcls[i]->getRegVar()->getPhyReg()->asGreg()->getRegNum();
        gra.addBundleConflictDcl(dcls[j], dcls[i], fixedRow - (int)offset[j]);
      }
    }
```

**GPU results**

Setup:
- Arc Pro B70, Level Zero, 2.8 GHz; figures in TFLOP/s.
- Peak is 45.87 for FP16 SIMD32 and 22.93 otherwise.
- Each figure is the median over 4 interleaved rounds (each round: 3 timed launches after a warm-up; `results/gpu_stock_vs_patched.log`, summarized by `tools/summarize_gpu.py`).
- Outputs are identical between builds, checked with distinct inputs.

The probe is `a[k] = fma(a[k], m, ad)` with ILP independent chains:
- `m`/`ad` is a scalar kernel argument (S) or a per-lane value loaded before the loop (V);
- `_pad` adds one argument, so the scalars land in r4 instead of r3.

| kernel | IGC 2.42.6 | patched | change |
|---|---|---|---|
| FP16 SIMD32 `fma(a, c, s)`, 8 chains (the issue's kernel shape) | 34.89 | 45.87 | +31.5% |
| FP16 SIMD32 ILP4 SV | 42.45 | 45.51 | +7.2% |
| FP16 SIMD32 ILP4 VS_pad | 42.70 | 45.78 | +7.2% |
| FP16 SIMD32 ILP8 SV_pad | 35.20 | 45.87 | +30.3% |
| FP16 SIMD32 ILP8 VS | 41.71 | 45.87 | +10.0% |
| FP16 SIMD32 ILP16 SV_pad | 37.63 | 45.87 | +21.9% |
| FP16 SIMD32 ILP16 VS | 42.51 | 45.87 | +7.9% |
| FP16 SIMD16 ILP4 SS_pad | 21.70 | 22.90 | +5.5% |
| FP16 SIMD16 ILP4 SV_pad | 21.80 | 22.85 | +4.8% |
| FP16 SIMD16 ILP4 VS_pad | 22.45 | 22.90 | +2.0% |
| FP16 SIMD16 ILP16 SV_pad | 20.04 | 22.93 | +14.4% |
| FP16 SIMD16 ILP16 SS / VS (a) | 21.99 | 22.93 | +4.3% |
| FP16 SIMD16 ILP8 SS / VS (b) | 17.50 / 17.43 | 22.93 | +31.0% / +31.6% |
| FP32 SIMD16 ILP4 SV (c) | 16.06 | 19.68 | +22.5% |
| FP32 SIMD16 ILP8 SV_pad | 20.07 | 22.93 | +14.3% |
| FP32 SIMD16 ILP8 VS | 21.06 | 22.93 | +8.9% |
| FP32 SIMD16 ILP16 SV_pad | 20.97 | 22.93 | +9.3% |
| FP32 SIMD32 ILP4 SV_pad | 19.62 | 22.81 | +16.3% |
| FP32 SIMD32 ILP8 SV_pad | 20.67 | 22.92 | +10.9% |
| FP32 SIMD32 ILP16 SV_pad | 22.19 | 22.93 | +3.4% |
| FP32 SIMD32 ILP16 VS | 21.59 | 22.58 | +4.6% |
| Horner, 8 scalar coefficients, FP32 | 21.10 | 22.74 | +7.8% |
| FP16 SIMD32, 48 chains, SV | 40.12 | 44.66 | +11.3% |
| FP16 SIMD32, 48 chains, VS (d) | 45.22 | 44.77 | −1.0% |
| FP32 `acc = fma(x, s, acc); x = fma(x, acc, s)` (latency-bound) | 13.09 | 13.05 | −0.3% |

Notes:
- (a) This is mostly the loop-counter bank effect and an RA mode change (local first-fit → round-robin), not conflict removal.
- (b) Stock runs in the slow conflict-free mode described above. The gain is not a conflict effect.
- (c) This kernel is conflict-free now. FP32 SIMD16 ILP4 is latency-bound at 19.05-19.69 TF in every layout.
- (d) Known regression. RA moves from local first-fit to hybrid allocation, which puts the loop counter in r3, the GRF of the scalar operand of all 96 `mad`s. We have not yet tested whether that placement is the cause.

Across all 98 timed kernels whose code changes (probe, variants, regress, fma2_vs; `results/gpu_summary.txt`):
- 49 are more than 0.5% faster;
- one is more than 0.5% slower (d);
- every output is identical between builds.

**Compile-only results**

These use standalone GenX_IR with the exact vISA options IGC used, on 483 kernels:
- the probe matrix;
- 64 more FMA variants with ILP up to 96;
- 7 small kernels;
- 40 SYCL kernels;
- 274 kernels from IGC's ocloc tests.

Results:
- No change in instruction count or spill size in any kernel.
- 27 kernels change RA mode:
  - 16 local first-fit → local round-robin;
  - 8 graph coloring without bank reduction → local round-robin or hybrid;
  - 3 local → hybrid. These are high register pressure; one of them is the −1.0% case above.
- Static count of conflict cycles per loop iteration, using the rule above. No kernel is predicted worse than stock.

| Kernel set | Stock → patched |
|---|---|
| Probe matrix | 140 → 36 |
| Extra FMA variants | 402 → 145 |
| SYCL kernels | 37.5 → 11.2 |

- ocloc tests: 5 of 274 kernels change; none has a `mad` loop.
- Byte-identical to stock with `-noPreAssignedBankBCR`, with `-enableBundleCR 1`, and on `-platform` XE3, XE3P_CRI, PVC, DG2, MTL, ARL and TGLLP. LNL changes the same way as BMG.
- `-verifyra` and `-TotalGRFNum 256`: no new failures.
- No new compiler warnings under -Wall -Wextra, and clang-format is clean.

**Limitations**
- **Measurement scope.** One card at 2.8 GHz, 128-GRF mode, full occupancy, FP `mad` only. Not measured:
  - LNL (also Xe2, and covered by the gate);
  - 256-GRF mode;
  - lower occupancy;
  - other three-source opcodes (add3, bfn, dp4a, ...).
- **Test method.** Only standalone GenX_IR replays and patched zebins were used. There is no full libigc build or LIT run yet. Kernels whose code size changes (some ILP64/96 variants) and the SYCL kernels were compiled but not timed.
- **The −1.0% case above.**
- **Graph-coloring RA.** It has no sub-GRF bundle check, so kernels that skip local RA keep the stock behaviour for FP16 SIMD16.
- **Loop-counter bank effect.** It is handled only for two values in one instruction, as with `acc`/`x` above, not as a loop-level constraint.
- **`//.BankConflicts`.** It is unchanged and still under-reports these cases.
- **Non-OpenCL shaders.** They are unchanged, because they build with `-enableBundleCR 1`. Extending the change to them would need the bundle pairs registered independently of that option, and its own validation.

## Files

- `xe2_bank.patch`: the patch (`git apply` on v2.42.6; applies to master dbb137d with line offsets).
- `src/`: test kernels (`probe.cl` is the 96-kernel ILP x S/V x half/float x SIMD16/32 matrix; `fma2_vs.cl` is the parent
  directory's `fma2.cl` written as `a = fma(a, c, s)`; `variants*.cl` and `regress.cl` are extra FMA shapes and small kernels) and
  Level Zero runners (`runprobe.cpp`, `runvar.cpp`, `runreg.cpp`: `<runner> <zebin> <kernel> <device> <iters> <reps>`;
  build with `g++ -O2 -o runprobe runprobe.cpp -lze_loader`).
- `tools/bcx.py`: static counter of the rule above for the hottest loop of an IGA `.asm` (with `bc16.py`, `bc.py`, `fx.py`,
  `loop.py`). `python3 tools/bcx.py ../asm/v0.asm ../asm/v1.asm` prints the predicted extra cycles per iteration and TFLOP/s
  (45.87 and 42.64 predicted; 45.87 and 42.84 measured).
- `results/rename/`: the IGA register-rename experiments behind the rule (`half_simd16.log`, `float_simd32*.log`; the rename lists
  are in `specs_*`). Every row is one renamed binary: same instructions, SWSB and size, output checksum checked.
- `results/gpu_stock_vs_patched.log`: stock IGC 2.42.6 vs patched, all changed kernels, 4 interleaved rounds on one B70,
  with the GPU frequency read after each launch (a 0 or 2633 reading is the card already idling after the launch).
- `results/compile/`: compile-only comparisons (stock / first patch revision / revision 2 / final) per kernel set, from
  standalone GenX_IR replays of the vISA that IGC 2.42.6 emitted: RA mode, instruction count, spill size and the static counter.
  `*_LNL.txt` are the same kernels finalized for Lunar Lake (not measured on hardware).

The patched kernels were produced by re-finalizing IGC's own vISA dumps with a standalone GenX_IR built from v2.42.6 plus the
patch (it reproduces IGC's output bit for bit without the patch) and splicing the new `.text` sections into the ocloc zebin.

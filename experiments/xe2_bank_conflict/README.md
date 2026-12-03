# Xe2 GRF bank conflicts in three-source `mad`: register-swap reproducer

On an Intel Arc Pro B70 (Xe2, BMG-G31), an FP16 SIMD32 `fma(a, scalar, vector)` loop can lose up to ~11 % of peak. The
cause is the registers the compiler assigns: some `mad`s get three source operands that are distinct GRFs in the same bank
(reg % 2). This directory shows the effect causally. One compiled kernel is disassembled with IGA; only GRF numbers are
renamed; it is reassembled, patched into the original binary, and run through Level Zero. The instructions, SWSB annotations
and code size are unchanged, and the outputs are bit-identical.

## Result (B70, 2.8 GHz, FP16 peak 45.87 TFLOP/s)

| variant | change vs. the compiler's allocation | `mad`s with 3 distinct same-bank GRF sources | TFLOP/s |
|---|---|---|---|
| v0 | none | 0 / 128 | 45.87 |
| v2 | `r50 -> r52` (src0 stays even) | 0 / 128 | 45.87 |
| v1 | `r50 -> r49` (src0 moves to the odd bank of src2 = r3.4) | 31 / 128 | 42.84 |
| dose variants | v1 plus chain registers moved between banks | 11 ... 54 / 128 | 44.53 ... 40.94 |

The only difference between v0 and v1 is one register:

```
v0:  mad (32|M0)  acc0.0<1>:hf  r50.0<1;0>:hf  r87.0<1;0>:hf  r3.4<0>:hf  {I@4}   (src0 even, src1 odd, src2 odd)
v1:  mad (32|M0)  acc0.0<1>:hf  r49.0<1;0>:hf  r87.0<1;0>:hf  r3.4<0>:hf  {I@4}   (all three sources odd)
```

This is the first `mad` of the loop at label `L720` in `asm/v0.asm` and `asm/v1.asm`; every occurrence of r50 changes the same way.

A linear fit over 13 variants (`results_dose.txt`) gives: extra cycles per 128-`mad` loop = 0.40 + 0.279 x (such `mad`s),
with r = 0.996. Each `mad` whose three sources are distinct GRFs in one bank costs ~0.28 issue cycles at full occupancy
(8 threads per XVE). `mad`s with an accumulator source, and `mad`s with src0 and src2 in one bank but src1 in the other,
cost nothing measurable.

IGC's Xe2 bank-conflict model (`visa/G4_BB.cpp`, `emitBankConflictXe`) treats operands repeated from the previous
instruction (here the loop-invariant src0 and src2) as read-suppressed before checking banks. It therefore reports
`//.BankConflicts: 0-1` for these kernels, and register allocation does not avoid the pattern.

## Files

- `fma2.cl`: the kernel. 8 independent chains of `a = fma(a, s, c)`, half, sub-group 32, unrolled 4.
- `bin/fma2_bmg.bin`: the zebin used. Built with `ocloc compile -file fma2.cl -device bmg-g31 -options "-cl-std=CL2.0"`
  (ocloc 26.05, IGC 2.42.6).
- `asm/v0.asm`, `asm/v1.asm`, `asm/v2.asm`: the IGA text of the original and of two renamed variants.
- `zebin.py`: list, extract and replace an ELF section of a zebin (same size).
- `regs.py`: registers used, send-message ranges and free registers.
- `rename.py`: whole-kernel GRF renames, `OLD:NEW ...`.
- `all3.py`: counts loop `mad`s with three distinct same-bank GRF sources.
- `dose.py`: generates the dose-response variants from `v1.asm`.
- `runbin.cpp`: Level Zero runner. It loads the native zebin, launches 262144 work-items (4 waves on 32 Xe cores), and
  reports TFLOP/s by wall clock plus an output checksum.
- `reproduce.sh`: runs everything end to end.
- `results_*.txt`: the measurements above.
- `igc_patch/`: a proposed IGC register-allocation patch series for this (limitations are listed there), the
  refined hardware rule (bank and bundle) from several hundred more renames, and stock-vs-patched GPU timings on IGC
  master. See `igc_patch/README.md`.
- `sycl_probe/fma2probe.cpp`: the SYCL source-level probe (same `fma` with the multiplier and addend as a scalar
  argument or a per-work-item value, half and float, sub-group 16 and 32). Different variants get different register
  allocations from IGC and run at 89-100 % of peak. Build with `icpx -fsycl -O3 -fp-model=precise fma2probe.cpp`.

## Reproduce

Needs `ocloc`, the Level Zero loader and headers (`libze-dev`), Python 3, and IGA. IGA is built from
https://github.com/intel/intel-graphics-compiler with `cmake -S visa/iga -B build && make -C build iga_exe`; the result is
`build/IGAExe/iga64`.

```
IGA=/path/to/iga64 DEVICE=0 ./reproduce.sh
```

A different ocloc/IGC version may allocate other registers, so `reproduce.sh` uses the provided `bin/fma2_bmg.bin` unless
`REBUILD=1`. If you rebuild, choose the renames from `regs.py` and `all3.py` output for the new allocation.

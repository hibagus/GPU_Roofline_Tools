# CUDA: NVIDIA Blackwell B200 / B300

Build with `-DGPU_RUNTIME=CUDA` (CUDA 13.x; see the top-level README). Binaries in `bin/`:

| binary | measures |
|---|---|
| `micro` | FP64/FP32 FMA and add pipes, DMMA/HMMA/IMMA tensor throughput, dependent-chain latency, execution units per SM (issue-rate and latency vs active lanes), SM scaling, threads per block, burst behaviour, FP64 conversions/compares, SFU/MUFU and math-library functions (rate, latency, accuracy, FMA-only software equivalents), memory hierarchy sweep |
| `micro_sm100` | the same source compiled for sm_100 only (no PTX): on a B300 (sm_103) the driver must run B200 machine code |
| `gemm_bench` | cuBLAS / cuBLASLt GEMM in FP64, FP32, TF32, BF16, FP16, FP8, NVFP4, INT8; DGEMM/ZGEMM FP64 emulation (Ozaki schemes in cuBLAS 13.x: automatic and fixed mantissa bits) with error against a double-double reference, for inputs of controlled exponent range (φ) |
| `solver_bench` | cuSOLVER LU, Cholesky, symmetric eigensolver, native vs emulated FP64, with backward/forward error for condition numbers 1e2 / 1e8 / 1e14 |
| `test_dd` | host self-test of the double-double arithmetic (`include/GPU_Roofline_Tools/utils/cuda/dd.h`) |

Every binary prints one JSON object per measurement on stdout (GPU, clocks, driver/runtime versions, test parameters,
results), so outputs from different GPUs can be compared directly.

## Running

`runs/cuda/pilot.sh STEP --gpu IDX --config NAME --root RESULTS --bin ../../bin [--lock FILE] [--expect-power W]`
runs one step on one GPU. Steps (each ≤ ~30 min; see the header of `pilot.sh`): `e0` platform record, `smoke`,
`micro`, `lanes`, `fp64x`, `burst`, `mmacheck`, `cvtrate`, `sfu`, `gemm`, `emu`, `emufull`, `solver`, `apps1`,
`appslong`, `lammps`, `gromacs`, `gromacs2`, `quda`, `qudalong`, `hpl`, `nsys-lammps`, `ncu-*`, `rtx`.
`runs/cuda/pilot_all.sh` runs several steps in sequence.

Each benchmark process goes through `run_step.sh`, which
- optionally takes a shared lock (`--lock`) so co-scheduled jobs on a shared node can be serialised,
- checks the GPU's enforced power limit against `--expect-power` (power-capped configurations),
- logs `nvidia-smi` telemetry (power, clocks, utilisation, memory) for every GPU at 100 ms,
- writes `manifest.json` (command, binary md5, source md5, git commit, start/end, exit code) next to stdout/stderr.

Applications (`apps1`, `appslong`, `lammps`, `gromacs*`, `quda*`) are built with `hpc_apps/cuda/build_*.sh` into
`APPS_ROOT` (default `~/gpu-apps`). `hpl` uses NVIDIA's HPC-Benchmarks tarball (`HPL_ROOT`, default
`~/hpc-benchmarks/cuda13`) on one GPU with native FP64, Ozaki-I and Ozaki-II emulation; it needs OpenMPI 4.x
(`MPIRUN`), and `HPL_SMALL=N` restricts it to native/Ozaki at one N for GPUs with reduced FP64 throughput.

## Analysis

- `analysis/cuda/sfu_table.py LABEL=RESULT_DIR[:SASS_MIX] ...`: SFU table side by side per GPU, with time-equivalent
  and work-equivalent FP32 FLOPs per SFU operation (`--md` for Markdown).
- `analysis/cuda/sass_mix.py SASS.txt`: instruction mix per step of the SFU kernels from `cuobjdump -sass`
  (FP32/FP64 FLOPs and MUFU ops per evaluated function).
- `analysis/cuda/emu_sweep.py LABEL=ROOT ...`: FP64 emulation speed vs accuracy across input ranges and settings.

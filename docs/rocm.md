# ROCm / HIP: AMD Instinct MI300X (CDNA3)

Build with `-DGPU_RUNTIME=HIP` (see the top-level README); the executable is `bin/amd_mi300x_bench`
(`bin/amd_mi300x_bench --help` lists the kernels, data types and launch options).

- `runs/rocm/scripts/`: one script per measurement (vector add/mul/FMA in FP16/32/64, MFMA/WMMA per data type on one
  CU and GPU-wide, rocBLAS/hipBLASLt GEMM per type combination). Run them from that directory; output goes to
  `runs/rocm/outputs/`.
- `runs/rocm/batch/`: batches of the above, each wrapped by `run_workload_monitor.sh` with a monitor from
  `monitors/rocm/` (power, clocks, temperature, HBM).
- `profiler/rocm/`: rocprofv2 counter list for gfx942, metric definitions (roofline, WMMA, FMA) and wrappers
  (`runprof_*.sh`); output goes to `profiler/rocm/outputs/`.

Toolchain note: the GEMM wrappers use rocBLAS FP8 and hipBLASLt xfloat32 headers from the ROCm 6.x series
(`rocblas/internal/rocblas_float8.h`, `hipblaslt/hipblaslt_xfloat32.h`); newer ROCm releases moved or removed them.

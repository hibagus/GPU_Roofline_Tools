# oneAPI / SYCL: Intel Arc Pro B70 (Xe2, Battlemage)

Build with `-DGPU_RUNTIME=SYCL` and the oneAPI compiler; the executable is `bin/intel_b70_bench`
(`bin/intel_b70_bench --help` lists the operations, data types and launch options).

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build-sycl -DGPU_RUNTIME=SYCL -DBUILD_MODE=Release -DCMAKE_CXX_COMPILER=icpx
cmake --build build-sycl -j
```

Tested with icpx / oneMKL 2026.0 and compute runtime 26.40 (Level Zero 1.18) on Ubuntu 25.10. The run scripts set
`ONEAPI_DEVICE_SELECTOR=level_zero:*`, so each GPU is listed once (OpenCL would list it again).

## What is measured

| Operation | Kernel | Data types |
|---|---|---|
| `V_ADD1/2`, `V_MUL1/2`, `V_FMA1/2/3` | vector ALU (XVE) chains, as in the ROCm kernels | fp64, fp32, fp16, bf16 |
| `M_WMMA` | XMX through `joint_matrix` (DPAS), tile 8x16x16 (bf16, fp16), 8x16x8 (tf32), 8x16x32 (int8) | bf16, fp16, tf32, int8 |
| `M_BLAS` | oneMKL GEMM (row major), fp32 accumulate | fp32, fp16, bf16 |

Launch geometry: `--min/max/step-subgroup` (sub-groups of 16 per work-group) and `--min/max/step-workgroup`.
The B70 has 32 Xe cores x 8 XVEs = 256 XVEs with 8 hardware threads each, so 16 sub-groups x 128 work-groups fill
every thread slot once.

### `--ilp`: independent chains

`--ilp N` gives each work-item (vector ops) or sub-group (`M_WMMA`) N independent dependency chains. Each work-item
still does the same number of operations (`NUM_LOOPS`, or `NUM_LOOPS_WMMA` tile products per sub-group), split
over the N chains, so the FLOP count does not change with N. `--ilp 1` is the CDNA3-paper kernel: one dependent
chain, so the result shows how much latency the hardware threads hide. Report peaks at a saturating ILP and keep
ILP 1 as a separate latency-exposed point. The CUDA tools use 8 chains for their peak.

B70 #0 (icpx 2026.0, compute runtime 26.40, 2026-12-01), 16 sub-groups x 256 work-groups (V_FMA3) or x 128 work-groups (M_WMMA):

| Kernel | ILP 1 | ILP 2 | ILP 4 | ILP 8 | ILP 16 | Spec at 2.8 GHz |
|---|---|---|---|---|---|---|
| V_FMA3 fp32 (TFLOPS) | 9.37 | 14.91 | 20.61 | 22.79 | 22.88 | 22.94 |
| V_FMA3 fp64 (TFLOPS) | 1.350 | 1.391 | 1.412 | 1.406 | 1.270 | 1.434 (1/16 rate) |
| M_WMMA bf16 (TFLOPS) | 183.3 | 183.4 | 183.4 | 183.4 | n/a | 183.5 |
| M_WMMA int8 (TOPS) | 366.5 | 367.0 | 366.8 | 366.8 | n/a | 367 |

With one chain, eight hardware threads per XVE are not enough to hide the FP32 FMA latency (41 % of peak).
FP64 runs at 1/16 of the FP32 rate, so one chain already comes close. XMX reaches its peak at ILP 1 when every
thread slot is busy.

## Scripts

- `runs/oneapi/scripts/`: one script per measurement, GPU-wide (`*_gpuWide.sh`: 16 sub-groups, 1-256
  work-groups) and on one Xe core (`*_singleCU.sh`: 1 work-group, 1-64 sub-groups). Environment: `ILP` (default 1),
  `DEVICE` (default 0). Run them from that directory; output goes to `runs/oneapi/outputs/`.
- `runs/oneapi/batch/`: batches of the above over operations and types. `ILPS` (default `"1 8"`) and `STEP_WG`
  (default 1) set the ILP values and the work-group step.

Clock counters: SYCL has no device clock on Xe2 (`ext_oneapi_clock_device` is not reported), so the clock columns
in the CSV are 0.

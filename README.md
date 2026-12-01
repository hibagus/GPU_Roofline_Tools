# GPU_Roofline_Tools

Empirical characterization tools for datacenter GPUs, in the spirit of the Empirical Roofline Tool (ERT):
measured compute and memory ceilings, instruction latency and execution-unit counts, library GEMM rates in every
precision, FP64 emulation, and real HPC applications. One repository, three GPU runtimes:

| Runtime | Hardware | What is here | Guide |
|---|---|---|---|
| **ROCm / HIP** | AMD Instinct MI300X (CDNA3, gfx942) | vector ALU and MFMA (WMMA) kernels, rocBLAS / hipBLASLt GEMM, rocprof metrics, power/clock/HBM monitors | [docs/rocm.md](docs/rocm.md) |
| **CUDA** | NVIDIA Blackwell B200 (sm_100) and Blackwell Ultra B300 (sm_103); also builds for Hopper (sm_90) and RTX PRO 6000 (sm_120) | FP64/FP32/tensor pipes, latency, execution units per SM, SFU/MUFU, memory; cuBLAS GEMM and FP64 emulation (Ozaki) speed vs accuracy; cuSOLVER; HPL and HPC application runners | [docs/cuda.md](docs/cuda.md) |
| **oneAPI / SYCL** | Intel Arc Pro B70 (Xe2, Battlemage) | vector ALU (XVE) and XMX (`joint_matrix`) kernels with an independent-chain (ILP) option, oneMKL GEMM | [docs/oneapi.md](docs/oneapi.md) |

## Build

CMake ≥ 3.21 selects the runtime with `GPU_RUNTIME`; executables go to `bin/`.

```bash
git submodule update --init            # argparse (ROCm benchmark only)

# AMD (ROCm)
cmake -S . -B build-hip  -DGPU_RUNTIME=HIP  -DBUILD_MODE=Release -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build-hip -j

# NVIDIA (CUDA 13.x; default targets 90;100a;103a;120)
cmake -S . -B build-cuda -DGPU_RUNTIME=CUDA -DBUILD_MODE=Release
cmake --build build-cuda -j

# Intel (oneAPI 2026, icpx)
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build-sycl -DGPU_RUNTIME=SYCL -DBUILD_MODE=Release -DCMAKE_CXX_COMPILER=icpx
cmake --build build-sycl -j
```

## Layout

```
CMakeLists.txt, cmake/         build (RocmSettings.cmake, CudaSettings.cmake, OneAPISettings.cmake, ExternalLibs.cmake)
include/GPU_Roofline_Tools/    headers: kernel/{rocm,oneapi}, launcher/{rocm,oneapi}, utils/{common,rocm,cuda,oneapi}
src/                           ROCm and oneAPI benchmark libraries (launchers, rocBLAS/hipBLASLt/oneMKL wrappers)
apps/rocm/                     amd_mi300x_bench
apps/oneapi/                   intel_b70_bench
apps/cuda/                     micro, micro_sm100, gemm_bench, solver_bench (standalone, JSON-lines output)
tests/cuda/                    host check of the double-double reference arithmetic
runs/rocm/{scripts,batch}      MI300X run scripts
runs/oneapi/{scripts,batch}    Arc Pro B70 run scripts
runs/cuda/                     step runner (pilot.sh), per-run wrapper with telemetry and manifest (run_step.sh)
profiler/rocm/                 rocprof counters, metrics and scripts
monitors/rocm/                 MI300X power / clock / temperature / HBM monitors
analysis/cuda/                 result tables (SFU, SASS instruction mix, emulation sweep)
hpc_apps/cuda/                 build scripts for the HPC applications used by runs/cuda (CloverLeaf, TeaLeaf,
                               XSBench, RSBench, LAMMPS, GROMACS, QUDA)
```

## License

GPL-3.0, see [LICENSE](LICENSE).

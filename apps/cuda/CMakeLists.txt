# NVIDIA benchmarks: standalone programs, one JSON line per measurement on stdout.
#   micro        FP64/FP32/tensor pipes, latency, execution units per SM, SFU/MUFU, memory (all CMAKE_CUDA_ARCHITECTURES)
#   micro_sm100  the same, B200 (sm_100) SASS only, no PTX: run on a B300 to test sm_100 code on sm_103 hardware
#   gemm_bench   cuBLAS/cuBLASLt GEMM in every precision, FP64 emulation (Ozaki) speed and accuracy
#   solver_bench cuSOLVER LU / Cholesky / syevd, native vs emulated FP64
find_package(OpenMP REQUIRED)
set(GRT_CUDA_LIBS OpenMP::OpenMP_CXX)

add_executable(micro micro.cu)
target_link_libraries(micro PRIVATE ${GRT_CUDA_LIBS})

add_executable(micro_sm100 micro.cu)
set_target_properties(micro_sm100 PROPERTIES CUDA_ARCHITECTURES "100-real")
target_link_libraries(micro_sm100 PRIVATE ${GRT_CUDA_LIBS})

add_executable(gemm_bench gemm_bench.cu)
target_link_libraries(gemm_bench PRIVATE CUDA::cublasLt CUDA::cublas ${GRT_CUDA_LIBS})

add_executable(solver_bench solver_bench.cu)
target_link_libraries(solver_bench PRIVATE CUDA::cusolver CUDA::cublasLt CUDA::cublas ${GRT_CUDA_LIBS})

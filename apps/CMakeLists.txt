set(EXECUTABLE_OUTPUT_PATH ${CMAKE_SOURCE_DIR}/bin)

if("${GPU_RUNTIME}" STREQUAL "SYCL")
    # Intel ARC Pro B70 Benchmark
    set(INTEL_B70_BENCH_EXECUTABLE_NAME "intel_b70_bench")
    add_executable(${INTEL_B70_BENCH_EXECUTABLE_NAME} intel_b70_benchmark.cpp)
    add_dependencies(${INTEL_B70_BENCH_EXECUTABLE_NAME} argparse)
    set_target_properties(${INTEL_B70_BENCH_EXECUTABLE_NAME}
                            PROPERTIES
                            CXX_STANDARD 17)
    target_link_libraries(${INTEL_B70_BENCH_EXECUTABLE_NAME}
                          PRIVATE ${PROJECT_INTEL_BENCH} external_argparse ${ONEMKL_LIBRARIES})
else()
    # AMD MI300X GPU Benchmark
    set(AMD_MI300X_BENCH_EXECUTABLE_NAME "amd_mi300x_bench")
    add_executable(${AMD_MI300X_BENCH_EXECUTABLE_NAME} amd_mi300x_benchmark.cpp)
    add_dependencies(${AMD_MI300X_BENCH_EXECUTABLE_NAME} argparse)
    set_target_properties(${AMD_MI300X_BENCH_EXECUTABLE_NAME}
                            PROPERTIES
                            HIP_SEPARABLE_COMPILATION ON
                            HIP_RESOLVE_DEVICE_SYMBOLS ON
                            HIP_ARCHITECTURES ${GPU_ARCHITECTURE_SUPPORT}
                            CXX_STANDARD 17)
    target_link_libraries(${AMD_MI300X_BENCH_EXECUTABLE_NAME}
                          PRIVATE ${PROJECT_AMD_BENCH} external_argparse -lrocblas -lhipblaslt)
endif()
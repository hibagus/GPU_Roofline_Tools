# Intel Arc Pro B70 (Xe2) benchmark: vector ALU, XMX (joint_matrix) and oneMKL GEMM
set(INTEL_B70_BENCH_EXECUTABLE_NAME "intel_b70_bench")
add_executable(${INTEL_B70_BENCH_EXECUTABLE_NAME} intel_b70_benchmark.cpp)
add_dependencies(${INTEL_B70_BENCH_EXECUTABLE_NAME} argparse)
set_target_properties(${INTEL_B70_BENCH_EXECUTABLE_NAME} PROPERTIES CXX_STANDARD 17)
target_link_libraries(${INTEL_B70_BENCH_EXECUTABLE_NAME}
                      PRIVATE ${PROJECT_INTEL_BENCH} external_argparse ${ONEMKL_LIBRARIES})

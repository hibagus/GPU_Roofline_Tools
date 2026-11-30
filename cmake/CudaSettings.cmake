# CUDA settings for the NVIDIA benchmarks (apps/cuda). Default architectures are set in the top-level
# CMakeLists.txt (before enable_language): 90;100a;103a;120. The arch-specific "a" targets are needed for the
# Blackwell-only instructions (tcgen05, packed MUFU.EX2).
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-fopenmp,-Wall")
if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
endif()

# OneAPI / DPC++ build settings for Intel ARC Pro B70 (Xe2-HPG, Battlemage)
#
# Prerequisites:
#   - Intel oneAPI Base Toolkit installed (icpx DPC++ compiler)
#   - Intel GPU driver with level-zero or OpenCL runtime
#
# Configure with:
#   cmake .. -DGPU_RUNTIME=SYCL -DBUILD_MODE=Release \
#            -DCMAKE_CXX_COMPILER=icpx

# Verify the expected compiler is in use
if(NOT "${CMAKE_CXX_COMPILER_ID}" MATCHES "IntelLLVM|Clang")
    message(WARNING
        "Expected icpx (IntelLLVM) for SYCL support. "
        "Got: ${CMAKE_CXX_COMPILER_ID}. "
        "Set CMAKE_CXX_COMPILER=icpx.")
endif()

# Target architecture label used in the executable target name
set(GPU_ARCHITECTURE_SUPPORT_SYCL "bmg")  # Battlemage (ARC B-series)

# Base SYCL flag — JIT compilation via SPIR-V, portable across Intel GPUs.
# Switch the commented lines below for AOT compilation targeting B70 only:
#   set(SYCL_COMPILE_FLAGS "-fsycl -fsycl-targets=spir64_gen -Xs \"-device ${GPU_ARCHITECTURE_SUPPORT_SYCL}\"")
set(SYCL_COMPILE_FLAGS "-fsycl")

if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${SYCL_COMPILE_FLAGS} -g")
elseif("${CMAKE_BUILD_TYPE}" STREQUAL "Profile")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${SYCL_COMPILE_FLAGS} -gline-tables-only -O2")
elseif("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${SYCL_COMPILE_FLAGS} -O3")
else()
    message(FATAL_ERROR "Invalid CMAKE_BUILD_TYPE. Choose Debug, Profile, or Release.")
endif()

# Propagate -fsycl to the linker as well (required for SYCL device linking)
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${SYCL_COMPILE_FLAGS}")

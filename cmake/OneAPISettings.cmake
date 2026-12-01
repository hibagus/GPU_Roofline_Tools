# OneAPI / DPC++ build settings for Intel ARC Pro B70 (Xe2-HPG, Battlemage)
#
# ARC Pro B70 hardware:
#   32 Xe-cores, 256 Xe Vector Engines (XVEs), 256 XMX engines
#   Peak clock: 2800 MHz (boost) / 2280 MHz (base)
#   FP32 peak: 22.94 TFLOPS  |  Int8 peak: 367 TOPS
#   TBP: 230 W  |  PCIe 5.0 x16  |  Device ID: 0xE223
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

# ARC Pro B70 architecture: Battlemage G31 (BMG), Device ID 0xE223
set(GPU_ARCHITECTURE_SUPPORT_SYCL "bmg")

# Base SYCL flag — JIT compilation via SPIR-V, portable across Intel GPUs.
# For AOT compilation targeting ARC Pro B70 specifically, use one of:
#   By architecture codename: -fsycl-targets=spir64_gen -Xs "-device ${GPU_ARCHITECTURE_SUPPORT_SYCL}"
#   By PCI device ID:         -fsycl-targets=spir64_gen -Xs "-device 0xE223"
#
#   set(SYCL_COMPILE_FLAGS "-fsycl -fsycl-targets=spir64_gen -Xs \"-device 0xE223\"")
# -fp-model=precise: icpx defaults to fast math, which lets the compiler reassociate the dependent FMA/ADD/MUL
# chains of the vector kernels (and fold iterations). The kernels use sycl::fma, so FMAs stay fused.
set(SYCL_COMPILE_FLAGS "-fsycl -fp-model=precise")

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

# oneMKL — required for M_BLAS (GEMM) benchmarking.
# The MKL CMake config ships with the Intel oneAPI Base Toolkit and sets up
# the MKL::MKL imported target automatically.
find_package(MKL CONFIG REQUIRED)
message(STATUS "oneMKL found: ${MKL_VERSION}")
# The SYCL (GPU) BLAS entry points live in the MKL_SYCL target; MKL::MKL alone is the host library.
if(TARGET MKL::MKL_SYCL)
    set(ONEMKL_LIBRARIES MKL::MKL_SYCL)
else()
    set(ONEMKL_LIBRARIES MKL::MKL)
endif()

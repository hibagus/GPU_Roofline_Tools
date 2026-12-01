cmake_minimum_required(VERSION 3.21 FATAL_ERROR)

# Declare Project Name and Project Type
set(PROJECT_NAME "GPU_Roofline_Tools")
project(${PROJECT_NAME} LANGUAGES CXX)

# Choose between HIP, CUDA or SYCL (Intel oneAPI, icpx)
set(GPU_RUNTIME "HIP" CACHE STRING "Switches between HIP, CUDA and SYCL")
set(GPU_RUNTIMES "HIP" "CUDA" "SYCL")
set_property(CACHE GPU_RUNTIME PROPERTY STRINGS ${GPU_RUNTIMES})

if(NOT "${GPU_RUNTIME}" IN_LIST GPU_RUNTIMES)
    set(ERROR_MESSAGE "GPU_RUNTIME is set to \"${GPU_RUNTIME}\".\nGPU_RUNTIME must be HIP, CUDA or SYCL.")
    message(FATAL_ERROR ${ERROR_MESSAGE})
endif()

# Default NVIDIA targets (must be set before enable_language): Hopper, Blackwell B200 (sm_100a),
# Blackwell Ultra B300 (sm_103a), RTX PRO 6000 (sm_120). Override with -DCMAKE_CUDA_ARCHITECTURES=...
if("${GPU_RUNTIME}" STREQUAL "CUDA" AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "90;100a;103a;120" CACHE STRING "CUDA architectures")
endif()

# Add HIP or CUDA language based on GPU_Runtime; Set standard to C++17.
# SYCL is plain C++ compiled by icpx -fsycl (set in cmake/OneAPISettings.cmake), so it needs no extra language.
if("${GPU_RUNTIME}" STREQUAL "SYCL")
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
else()
    enable_language(${GPU_RUNTIME})
    set(CMAKE_${GPU_RUNTIME}_STANDARD 17)
    set(CMAKE_${GPU_RUNTIME}_EXTENSIONS OFF)
    set(CMAKE_${GPU_RUNTIME}_STANDARD_REQUIRED ON)
endif()


# prevent in source builds
if("${PROJECT_SOURCE_DIR}" STREQUAL "${PROJECT_BINARY_DIR}")
    message(SEND_ERROR "In-source builds are not allowed.")
endif()

if("${GPU_RUNTIME}" STREQUAL "CUDA")
    find_package(CUDAToolkit REQUIRED)
elseif ("${GPU_RUNTIME}" STREQUAL "HIP")
    find_package(ROCM CONFIG REQUIRED)
    if (${ROCM_FOUND})
        if(NOT DEFINED ROCM_ROOT)
            set(ROCM_ROOT "/opt/rocm" CACHE PATH "Path to which ROCM has been installed")
        endif()
        list(APPEND CMAKE_PREFIX_PATH "${ROCM_ROOT}")
    endif()
endif()

# GPU Runtime Selector
#if("${GPU_RUNTIME}" STREQUAL "CUDA")
#   find_package(CUDA REQUIRED)
#   enable_language(CUDA)
#elseif ("${GPU_RUNTIME}" STREQUAL "ROCM")
#   find_package(ROCM CONFIG REQUIRED)
#   if (${ROCM_FOUND})
#        if(NOT DEFINED ROCM_ROOT)
#            set(ROCM_ROOT "/opt/rocm" CACHE PATH "Path to which ROCM has been installed")
#        endif()
#        include_directories(${ROCM_ROOT}/include)
#   endif()
#   enable_language(HIP)
#else()
#    message(FATAL_ERROR "Unrecognized GPU Runtime Mode")
#endif()
#
#set(GPU_RUNTIMES "ROCM" "CUDA")
#set_property(CACHE GPU_RUNTIME PROPERTY STRINGS ${GPU_RUNTIMES})

# set to Release to enable optimization
#        Debug for debugging
if(NOT BUILD_MODE)
    set(BUILD_MODE "Release")
endif()
if("${BUILD_MODE}" STREQUAL "Debug")
    set(CMAKE_BUILD_TYPE Debug)
elseif("${BUILD_MODE}" STREQUAL "Release")
    set(CMAKE_BUILD_TYPE Release)
else()
    message(FATAL_ERROR "Unrecognized build mode")
endif()

# Runtime Settings
if("${GPU_RUNTIME}" STREQUAL "CUDA")
    include(cmake/CudaSettings.cmake)
elseif ("${GPU_RUNTIME}" STREQUAL "HIP")
    include(cmake/RocmSettings.cmake)
elseif ("${GPU_RUNTIME}" STREQUAL "SYCL")
    include(cmake/OneAPISettings.cmake)
endif()

# interface library for external library (argparse, used by the ROCm and oneAPI benchmarks)
if("${GPU_RUNTIME}" STREQUAL "HIP" OR "${GPU_RUNTIME}" STREQUAL "SYCL")
    include(cmake/ExternalLibs.cmake)
endif()

# add project include dirs for everything
include_directories(${CMAKE_SOURCE_DIR}/include)

# include ROCM directory
#if("${GPU_RUNTIME}" STREQUAL "HIP")
#    include_directories(${ROCM_ROOT}/include)
#endif()

# add project library
set(PROJECT_AMD_BENCH "amdbenchlib" )
set(PROJECT_INTEL_BENCH "intelbenchlib")

# Add Source Code and Apps
#   HIP : AMD CDNA (MI300X) benchmark library in src/ + apps/rocm
#   CUDA: NVIDIA (Hopper, Blackwell B200/B300, RTX PRO 6000) standalone benchmarks in apps/cuda + tests/cuda
#   SYCL: Intel Xe (Arc Pro B70, Xe2) benchmark library in src/ + apps/oneapi
if("${GPU_RUNTIME}" STREQUAL "HIP" OR "${GPU_RUNTIME}" STREQUAL "SYCL")
    add_subdirectory(src)
endif()
add_subdirectory(apps)
if("${GPU_RUNTIME}" STREQUAL "CUDA")
    add_subdirectory(tests/cuda)
endif()
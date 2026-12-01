add_sources(PROJECT_AMD_SRC 
            rocm/kernel_launch_wmma.hip
            rocm/kernel_launch_vector.hip
            rocm/kernel_device_init.hip
            rocm/rocblas_launch.hip
            rocm/hipblaslt_launch.hip
)

add_sources(PROJECT_INTEL_SRC
            oneapi/kernel_launch_vector.cpp
            oneapi/kernel_launch_xmx.cpp
            oneapi/kernel_device_init.cpp
            oneapi/onemkl_launch.cpp
)

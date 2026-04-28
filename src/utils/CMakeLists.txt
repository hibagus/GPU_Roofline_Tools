add_sources(PROJECT_AMD_SRC
            common/metrics.cpp
)

# metrics.cpp is shared; include it for the Intel build as well
add_sources(PROJECT_INTEL_SRC
            common/metrics.cpp
)
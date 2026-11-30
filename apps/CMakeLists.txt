# All executables go to <repo>/bin, as the run scripts expect.
set(EXECUTABLE_OUTPUT_PATH ${CMAKE_SOURCE_DIR}/bin)
if("${GPU_RUNTIME}" STREQUAL "HIP")
    add_subdirectory(rocm)
else()
    add_subdirectory(cuda)
endif()

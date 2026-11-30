# Host-only check of the double-double (dd.h) arithmetic used for accuracy references, against __float128.
add_executable(test_dd test_dd.cpp)
set_target_properties(test_dd PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
target_link_libraries(test_dd PRIVATE quadmath)

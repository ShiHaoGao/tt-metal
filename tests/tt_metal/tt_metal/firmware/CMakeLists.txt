add_executable(unit_tests_niu_handoff
    test_niu_handoff.cpp
    ../context/test_niu_handoff_receiver.cpp)
target_compile_features(unit_tests_niu_handoff PRIVATE cxx_std_20)
target_include_directories(unit_tests_niu_handoff BEFORE PRIVATE
    "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>")
target_link_libraries(unit_tests_niu_handoff PRIVATE test_metal_common_libs)
set_target_properties(unit_tests_niu_handoff PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/test/tt_metal)
gtest_discover_tests(unit_tests_niu_handoff
    TEST_PREFIX "unit_tests_niu_handoff."
    PROPERTIES ENVIRONMENT "TT_METAL_RUNTIME_ROOT=${PROJECT_BINARY_DIR}/.."
    DISCOVERY_TIMEOUT 60)

add_executable(unit_tests_worker_tensix_boot_state test_worker_tensix_boot_state.cpp)
target_compile_features(unit_tests_worker_tensix_boot_state PRIVATE cxx_std_20)
target_include_directories(unit_tests_worker_tensix_boot_state BEFORE PRIVATE
    "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>")
target_link_libraries(unit_tests_worker_tensix_boot_state PRIVATE test_metal_common_libs)
set_target_properties(unit_tests_worker_tensix_boot_state PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/test/tt_metal)
gtest_discover_tests(unit_tests_worker_tensix_boot_state
    TEST_PREFIX "unit_tests_worker_tensix_boot_state." DISCOVERY_TIMEOUT 60)
list(APPEND METAL_TEST_TARGETS unit_tests_worker_tensix_boot_state)

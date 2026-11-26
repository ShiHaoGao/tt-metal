set(Python3_FIND_STRATEGY LOCATION)
find_package(Python3 REQUIRED COMPONENTS Development)

add_subdirectory(unit_tests/gtests)
add_subdirectory(benchmark/cpp)
add_subdirectory(tracy/cpp)
add_subdirectory(lab_examples)

# Current final TTNN test sources create meshes/device tensors; OBJECT/PCH helpers stay resource-free.
foreach(_device_resource_consumer
    unit_tests_ttnn
    unit_tests_ttnn_ccl
    unit_tests_ttnn_ccl_ops
    unit_tests_ttnn_ccl_multi_tensor
    unit_tests_ttnn_accessor
    unit_tests_ttnn_tensor
    test_ccl_multi_cq_multi_device
    unit_tests_ttnn_emitc
    unit_tests_ttnn_mock_allocator
    unit_tests_dual_rank_2x4
    unit_tests_dual_rank_2x4_to_string
    unit_tests_dual_rank_2x2
    unit_tests_pipeline_2x4
    unit_tests_cross_process_d2d
    cross_process_h2d_stream_service_test
    cross_process_d2h_stream_service_test
    unit_tests_ttnn_udm
    test_get_programs_perf_data
    test_lab_eltwise_binary
    test_lab_multicast
)
    add_dependencies(${_device_resource_consumer} hw_toolchain)
endforeach()

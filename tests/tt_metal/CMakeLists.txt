add_subdirectory(distributed)
add_subdirectory(tt_fabric)
add_subdirectory(tt_metal)
add_subdirectory(test_utils)
add_subdirectory(multihost)
add_subdirectory(tools)

# These source inventories exercise real mesh/program/device dispatch.
foreach(_device_resource_consumer
    distributed_unit_tests
    distributed_benchmarks
    distributed_multiprocess_tests
    multiproc_loopback_test
    fabric_unit_tests
    fabric_smoke_tests
    test_tt_fabric
    bench_unicast
    test_addrgen_write
    test_bandwidth_telemetry_validation
    multi_host_fabric_tests
    test_mesh_socket_main
    multi_host_ttswitch_tests
    unit_tests_single_host_pipeline
    unit_tests_pipeline
)
    add_dependencies(${_device_resource_consumer} hw_toolchain)
endforeach()

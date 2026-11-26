# Tools subdirectory
# This directory contains various development and deployment tools

add_subdirectory(scaleout)

if(TT_METAL_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# These scaleout entrypoints initialize the fabric mesh; descriptor/RDMA utilities do not.
foreach(_device_resource_consumer
    run_cluster_validation
    run_fabric_manager
)
    if(TARGET ${_device_resource_consumer})
        add_dependencies(${_device_resource_consumer} hw_toolchain)
    endif()
endforeach()

# Triage workload executables exist only in the enabled tests subtree.
foreach(_device_resource_consumer
    triage_hang_app_add_2_integers_hang
    triage_hang_app_ttnn_add_integers_hang
)
    if(TARGET ${_device_resource_consumer})
        add_dependencies(${_device_resource_consumer} hw_toolchain)
    endif()
endforeach()

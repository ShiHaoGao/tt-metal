# Tools subdirectory
# This directory contains various development and deployment tools

add_subdirectory(scaleout)

if(TT_METAL_BUILD_TESTS)
    add_subdirectory(tests)
endif()

foreach(_dep run_cluster_validation run_fabric_manager triage_hang_app_add_2_integers_hang triage_hang_app_ttnn_add_integers_hang)
    if(TARGET ${_dep})
        add_dependencies(${_dep} hw_toolchain)
    endif()
endforeach()

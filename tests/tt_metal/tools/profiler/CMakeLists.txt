set(PROFILER_TEST_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/test_full_buffer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_timestamped_events.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_active_eth_slow_dispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_streaming_profiler_decode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_streaming_profiler_fetch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_sync_events.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_profiler_raw_data.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_profiler_counter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_profiler_clock_registers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/test_profiler_layout.cpp
)

foreach(TEST_SRC ${PROFILER_TEST_SRCS})
    get_filename_component(TEST_NAME ${TEST_SRC} NAME_WE)
    set(TEST_TARGET profiler_${TEST_NAME})

    add_executable(${TEST_TARGET} ${TEST_SRC})
    target_link_libraries(${TEST_TARGET} PRIVATE tt_metal)

    target_include_directories(
        ${TEST_TARGET}
        PRIVATE
            "$<TARGET_PROPERTY:Metalium::Metal,INCLUDE_DIRECTORIES>"
            ${CMAKE_CURRENT_SOURCE_DIR}
    )

    set_target_properties(
        ${TEST_TARGET}
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY
                ${PROJECT_BINARY_DIR}/test/tt_metal/tools/profiler
            OUTPUT_NAME
                ${TEST_NAME}
    )
endforeach()

# These profiler sources build kernels; decode/fetch are host-side resource-free tools.
foreach(_device_resource_consumer
    profiler_test_full_buffer
    profiler_test_timestamped_events
    profiler_test_sync_events
    profiler_test_active_eth_slow_dispatch
)
    add_dependencies(${_device_resource_consumer} hw_toolchain)
endforeach()

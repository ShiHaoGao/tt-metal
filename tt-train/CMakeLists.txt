# tt-train must be built as part of tt-metal, not standalone
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    message(
        FATAL_ERROR
        "tt-train cannot be built standalone. "
        "Build from the tt-metal root directory using: ./build_metal.sh --build-tt-train"
    )
endif()

# tt-train source root for use by subdirectories
set(TT_TRAIN_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR} CACHE INTERNAL "tt-train source root")

set(TT_TRAIN_DATA_DIR "${CMAKE_CURRENT_BINARY_DIR}/data" CACHE INTERNAL
    "tt-train generated dataset directory")
file(MAKE_DIRECTORY "${TT_TRAIN_DATA_DIR}")

# Add cmake directory to module path for flatbuffers helper
list(PREPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

include(cmake/dependencies.cmake)

# ttnn header files are not clean against narrowing conversion checks
# therefore tt-train likely is not clean against them
# must disable checks to build with tt-metal as super project
add_compile_options("$<$<CXX_COMPILER_ID:Clang>:-Wno-c++11-narrowing>")
add_compile_options("$<$<CXX_COMPILER_ID:GNU>:-Wno-narrowing>")

# ttml projects

add_subdirectory(sources)
include(CTest)
enable_testing()
add_subdirectory(tests)

# These example entrypoints create a mesh device and dispatch training work.
# Keep their resource requirement on final targets; rng_simd and reusable
# ttml/PCH libraries remain outside this explicitly reviewed set.
foreach(_tt_train_device_example
    linear_regression
    linear_regression_ddp
    linear_regression_tp_dp
    sample_app
    mnist_mlp
    graph_capture
    nano_gpt
    llama_inference
    nano_gpt_aggregator
    nano_gpt_optimizer
)
    add_dependencies(${_tt_train_device_example} hw_toolchain)
endforeach()

# Convenience target that covers all tt-train build artifacts
add_custom_target(
    tt-train
    DEPENDS
        ttml
        ttml_tests
)

# These binding/example/test source closures initialize the actual device context.
foreach(_device_resource_consumer
    _ttml
    ttml_tests
    linear_regression
    linear_regression_ddp
    linear_regression_tp_dp
    sample_app
    mnist_mlp
    graph_capture
    nano_gpt
    llama_inference
    nano_gpt_aggregator
    nano_gpt_optimizer
    swiglu_fusion_benchmark
    moe_ffn_swiglu_benchmark
    swiglu_packed_benchmark
)
    add_dependencies(${_device_resource_consumer} hw_toolchain)
endforeach()

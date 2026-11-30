# Source files for tt_metal context tests
# Module owners should update this file when adding/removing/renaming source files

set(UNIT_TESTS_CONTEXT_SMOKE_SOURCES
    test_metal_env_api.cpp
    test_metal_context_api.cpp
    test_integration.cpp
    test_program_device_lifetime.cpp
)

set(UNIT_TESTS_WORKER_STREAM_STATE_SOURCES
    test_worker_stream_state_client.cpp
    test_pre_go_command_sequence.cpp)

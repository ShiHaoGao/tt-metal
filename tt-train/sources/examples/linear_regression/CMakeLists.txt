project(linear_regression)

set(SOURCES main.cpp)
add_executable(linear_regression ${SOURCES})
add_dependencies(linear_regression hw_toolchain)
target_link_libraries(linear_regression PRIVATE ttml)

tt_reuse_precompile_headers(linear_regression ttml_pch)

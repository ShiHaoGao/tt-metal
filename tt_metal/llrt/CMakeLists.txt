# Provide unique architecture specific translation units and include paths for each ARCH

include(sources.cmake)

add_library(llrt OBJECT ${LLRT_SRC})
add_library(Metalium::Metal::LLRT ALIAS llrt)

# Enable unity builds for faster compilation
TT_ENABLE_UNITY_BUILD(llrt)
tt_reuse_precompile_headers(llrt metal_common_pch)

add_subdirectory(hal)
add_dependencies(llrt hal_generate_dev_msgs_header)

target_link_libraries(
    llrt
    PUBLIC
        umd::tt-umd
        TT::Metalium::HostDevCommon
    PRIVATE
        HAL::1xx
        HAL::2xx
        Tracy::TracyClient
        nlohmann_json::nlohmann_json
        Reflect::Reflect
        yaml-cpp::yaml-cpp
        enchantum::enchantum
        TT::Metalium::Common
        tt-logger::tt-logger
        Metalium::Metal::Hardware
        ${CMAKE_DL_LIBS}
)
target_include_directories(llrt PUBLIC .)
target_compile_options(llrt PRIVATE -Wno-int-to-pointer-cast)

include(GNUInstallDirs)

set(TT_METAL_DEFAULT_INSTALL_ROOT "${CMAKE_INSTALL_FULL_LIBEXECDIR}/tt-metalium")
file(RELATIVE_PATH TT_METAL_RUNTIME_ROOT_FROM_LIBDIR
    "${CMAKE_INSTALL_FULL_LIBDIR}" "${CMAKE_INSTALL_FULL_LIBEXECDIR}/tt-metalium")
target_compile_definitions(llrt PRIVATE
    TT_METAL_INSTALL_ROOT="${TT_METAL_DEFAULT_INSTALL_ROOT}"
    TT_METAL_RUNTIME_ROOT_FROM_LIBDIR="${TT_METAL_RUNTIME_ROOT_FROM_LIBDIR}"
    TT_METAL_BUILD_ASSET_ROOT="${PROJECT_SOURCE_DIR}"
    TT_METAL_BUILD_RUNTIME_ROOT="${TT_METAL_RUNTIME_ROOT}")

if(TT_METAL_USE_EMULE)
    target_compile_definitions(llrt PRIVATE TT_METAL_USE_EMULE=1)
endif()

message(STATUS "TT_METAL_INSTALL_ROOT == ${TT_METAL_DEFAULT_INSTALL_ROOT}")

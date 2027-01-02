cmake_minimum_required(VERSION 3.16.0)
project(xpucc_hmos7_bench LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(NATIVERENDER_ROOT_PATH ${CMAKE_CURRENT_SOURCE_DIR})

add_library(entry SHARED
    napi_init.cpp
    bench_runner.cpp
    mslite_kirin_engine.cpp
    nnrt_online_engine.cpp
)

target_include_directories(entry PRIVATE
    ${NATIVERENDER_ROOT_PATH}
)

target_compile_options(entry PRIVATE
    -O3
    -Wall
    -Wextra
    -fno-fast-math
)

# Resolve official HarmonyOS NDK system libraries across API 12..26 (.so and .z.so sysroot stubs)
find_library(OHOS_MSLITE_LIB NAMES mindspore_lite_ndk mindspore_lite_ndk.z REQUIRED)
find_library(OHOS_NNCORE_LIB NAMES neural_network_core neural_network_core.z REQUIRED)
find_library(OHOS_NNRT_LIB NAMES neural_network_runtime neural_network_runtime.z)

target_link_libraries(entry PUBLIC
    libace_napi.z.so
    libhilog_ndk.z.so
    librawfile.z.so
    libdeviceinfo_ndk.z.so
    ${OHOS_MSLITE_LIB}
    ${OHOS_NNCORE_LIB}
)

if(OHOS_NNRT_LIB)
    target_link_libraries(entry PUBLIC ${OHOS_NNRT_LIB})
endif()

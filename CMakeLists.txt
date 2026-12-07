cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH})
        set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "Path to ROCm installation")
    else()
        set(ROCM_PATH "/opt/rocm" CACHE PATH "Path to ROCm installation")
    endif()
endif()
set(CMAKE_PREFIX_PATH "${ROCM_PATH}" ${CMAKE_PREFIX_PATH})
set(CMAKE_CXX_COMPILER "${ROCM_PATH}/bin/amdclang++" CACHE FILEPATH "" FORCE)
set(CMAKE_HIP_COMPILER "${ROCM_PATH}/bin/amdclang++" CACHE FILEPATH "" FORCE)
set(CMAKE_HIP_ARCHITECTURES "gfx1101;gfx1200" CACHE STRING "Target AMD GPU architectures")

project(qwen4-35b-hip LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(hip REQUIRED)

add_executable(qwen4-35b-hip
    src/main.cpp
    src/gguf.cpp
    src/json.cpp
    src/tokenizer.cpp
    src/wtile.cpp
    src/model.cpp
    src/engine.cpp
    src/server.cpp
    src/kernels/probe.hip
    src/kernels/wtile_gemm.hip
    src/kernels/qwen4_v2_ops.hip
)
target_include_directories(qwen4-35b-hip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ROCM_PATH}/include
)
target_compile_options(qwen4-35b-hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -isystem ${ROCM_PATH}/include>
)
target_link_libraries(qwen4-35b-hip PRIVATE hip::host pthread)
set_target_properties(qwen4-35b-hip PROPERTIES
    BUILD_RPATH "${ROCM_PATH}/lib"
    INSTALL_RPATH "${ROCM_PATH}/lib"
)

cmake_minimum_required(VERSION 3.20)
project(TensorRTZeroCopyEngine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target modern NVIDIA architectures (Turing sm_75, Ampere sm_80/sm_86, Orin sm_87, Ada sm_89)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;87;89")
endif()

# Compiler optimization flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -Xcompiler -Wall")

# Include directories
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

# Optional search for TensorRT libraries
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS /usr/include /usr/local/cuda/include /opt/tensorrt/include $ENV{TENSORRT_DIR}/include
)
find_library(TENSORRT_LIBRARY nvinfer
    HINTS /usr/lib /usr/local/cuda/lib64 /opt/tensorrt/lib $ENV{TENSORRT_DIR}/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu
)
find_library(TENSORRT_ONNXPARSER_LIBRARY nvonnxparser
    HINTS /usr/lib /usr/local/cuda/lib64 /opt/tensorrt/lib $ENV{TENSORRT_DIR}/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu
)

# 1. Memory and DMA Benchmark Executable
add_executable(cuda_memory_benchmark
    src/memory/cuda_memory_benchmark.cpp
)
target_include_directories(cuda_memory_benchmark PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(cuda_memory_benchmark PRIVATE CUDA::cudart)

# 2. Main TensorRT Zero-Copy Engine Target (when TensorRT is installed)
if(TENSORRT_LIBRARY AND TENSORRT_ONNXPARSER_LIBRARY)
    message(STATUS "TensorRT found at: ${TENSORRT_LIBRARY}")
    include_directories(${TENSORRT_INCLUDE_DIR})

    add_library(trt_zero_copy_core STATIC
        src/preprocess/cuda_preprocess.cu
        src/engine/trt_engine.cpp
    )
    target_include_directories(trt_zero_copy_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
    target_link_libraries(trt_zero_copy_core PUBLIC
        CUDA::cudart
        ${TENSORRT_LIBRARY}
        ${TENSORRT_ONNXPARSER_LIBRARY}
    )

    add_executable(tensorrt_engine_runner
        src/main.cpp
    )
    target_link_libraries(tensorrt_engine_runner PRIVATE trt_zero_copy_core)
else()
    message(WARNING "TensorRT library (nvinfer) not found in standard paths. You can build inside Docker or specify -DTENSORRT_DIR=<path>.")
endif()

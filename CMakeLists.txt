cmake_minimum_required(VERSION 3.20)
project(TensorRTZeroCopyEngine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86;89") # 86 = RTX 3050 (Ampere), 89 = RTX 4050 (Ada)
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")

find_package(CUDAToolkit REQUIRED)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS /usr/include /usr/local/cuda/include /opt/tensorrt/include $ENV{TENSORRT_DIR}/include
)
find_library(TENSORRT_LIBRARY nvinfer
    HINTS /usr/lib /usr/local/cuda/lib64 /opt/tensorrt/lib $ENV{TENSORRT_DIR}/lib /usr/lib/x86_64-linux-gnu
)
find_library(TENSORRT_ONNXPARSER_LIBRARY nvonnxparser
    HINTS /usr/lib /usr/local/cuda/lib64 /opt/tensorrt/lib $ENV{TENSORRT_DIR}/lib /usr/lib/x86_64-linux-gnu
)
find_library(TENSORRT_PLUGIN_LIBRARY nvinfer_plugin
    HINTS /usr/lib /usr/local/cuda/lib64 /opt/tensorrt/lib $ENV{TENSORRT_DIR}/lib /usr/lib/x86_64-linux-gnu
)

add_library(trt_zero_copy_core STATIC
    src/preprocess/cuda_preprocess.cu
    src/engine/trt_engine.cpp
)
target_include_directories(trt_zero_copy_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(trt_zero_copy_core PUBLIC
    CUDA::cudart
    ${TENSORRT_LIBRARY}
    ${TENSORRT_ONNXPARSER_LIBRARY}
    ${TENSORRT_PLUGIN_LIBRARY}
)

add_executable(tensorrt_engine_runner src/main.cpp)
target_link_libraries(tensorrt_engine_runner PRIVATE trt_zero_copy_core)
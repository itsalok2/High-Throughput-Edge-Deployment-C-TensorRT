cmake_minimum_required(VERSION 3.16)
project(HighThroughputEdgeCV LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find Required Packages
find_package(OpenCV REQUIRED)
find_package(OpenMP REQUIRED)

# =====================================================================
# Target 1: Module 0.1 (Baseline with AddressSanitizer)
# =====================================================================
add_executable(section01_baseline section_01/preprocess_hwc_to_chw01.cpp)
target_include_directories(section01_baseline PRIVATE ${OpenCV_INCLUDE_DIRS})
target_compile_options(section01_baseline PRIVATE -O3 -g -fsanitize=address)
target_link_options(section01_baseline PRIVATE -fsanitize=address)
target_link_libraries(section01_baseline PRIVATE ${OpenCV_LIBS})

# =====================================================================
# Target 2: Module 0.2 (RAII & Smart Pointers with AddressSanitizer)
# =====================================================================
add_executable(section02_raii section_02/preprocess_hwc_to_chw.cpp)
target_include_directories(section02_raii PRIVATE ${OpenCV_INCLUDE_DIRS})
target_compile_options(section02_raii PRIVATE -O3 -g -fsanitize=address)
target_link_options(section02_raii PRIVATE -fsanitize=address)
target_link_libraries(section02_raii PRIVATE ${OpenCV_LIBS})

# =====================================================================
# Target 3: Module 0.3 (Move Semantics & Zero-Copy with AddressSanitizer)
# =====================================================================
add_executable(section03_move section_03/move_semantics_benchmark.cpp)
target_include_directories(section03_move PRIVATE ${OpenCV_INCLUDE_DIRS})
target_compile_options(section03_move PRIVATE -O3 -g -fsanitize=address)
target_link_options(section03_move PRIVATE -fsanitize=address)
target_link_libraries(section03_move PRIVATE ${OpenCV_LIBS})

# =====================================================================
# Target 2: Optimized CPU Experiment (Multi-threaded OpenMP, No ASan)
# =====================================================================
add_executable(preprocess_hwc_to_chw_optimized section_01/preprocess_hwc_to_chw_optimized01.cpp)
target_include_directories(preprocess_hwc_to_chw_optimized PRIVATE ${OpenCV_INCLUDE_DIRS})
target_compile_options(preprocess_hwc_to_chw_optimized PRIVATE -O3)
target_link_libraries(preprocess_hwc_to_chw_optimized PRIVATE ${OpenCV_LIBS} OpenMP::OpenMP_CXX)

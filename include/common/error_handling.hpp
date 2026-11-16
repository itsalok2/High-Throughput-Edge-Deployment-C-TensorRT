#pragma once

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

/**
 * @brief CUDA check macro to catch and report runtime errors with file and line metadata.
 */
#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t status = (call);                                                         \
        if (status != cudaSuccess) {                                                         \
            std::ostringstream ss;                                                           \
            ss << "CUDA Error at " << __FILE__ << ":" << __LINE__                            \
               << " - " << cudaGetErrorString(status) << " (code: " << status << ")";        \
            throw std::runtime_error(ss.str());                                              \
        }                                                                                    \
    } while (0)

/**
 * @brief Checks the last kernel launch error.
 */
#define CUDA_CHECK_LAST()                                                                    \
    do {                                                                                     \
        cudaError_t status = cudaGetLastError();                                             \
        if (status != cudaSuccess) {                                                         \
            std::ostringstream ss;                                                           \
            ss << "CUDA Kernel Launch Error at " << __FILE__ << ":" << __LINE__              \
               << " - " << cudaGetErrorString(status) << " (code: " << status << ")";        \
            throw std::runtime_error(ss.str());                                              \
        }                                                                                    \
    } while (0)

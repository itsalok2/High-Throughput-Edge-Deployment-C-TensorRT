#pragma once

#include <iostream>
#include <string>
#include <NvInfer.h>

namespace edge_ai::engine {

/**
 * @brief Custom TensorRT Logger implementing nvinfer1::ILogger.
 * Provides fine-grained severity filtering and color-coded console output.
 */
class TrtLogger : public nvinfer1::ILogger {
public:
    explicit TrtLogger(Severity min_severity = Severity::kINFO)
        : min_severity_(min_severity) {}

    void log(Severity severity, const char* msg) noexcept override {
        if (severity > min_severity_) {
            return;
        }

        switch (severity) {
            case Severity::kINTERNAL_ERROR:
                std::cerr << "\033[1;31m[TRT INTERNAL ERROR] " << msg << "\033[0m\n";
                break;
            case Severity::kERROR:
                std::cerr << "\033[1;31m[TRT ERROR] " << msg << "\033[0m\n";
                break;
            case Severity::kWARNING:
                std::cout << "\033[1;33m[TRT WARNING] " << msg << "\033[0m\n";
                break;
            case Severity::kINFO:
                std::cout << "\033[1;32m[TRT INFO] " << msg << "\033[0m\n";
                break;
            case Severity::kVERBOSE:
                std::cout << "\033[1;36m[TRT VERBOSE] " << msg << "\033[0m\n";
                break;
        }
    }

    void set_min_severity(Severity severity) noexcept {
        min_severity_ = severity;
    }

private:
    Severity min_severity_;
};

} // namespace edge_ai::engine

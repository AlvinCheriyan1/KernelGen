#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

inline void cuda_check(cudaError_t result, const char* expression) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(result));
}
#define CUDA_CHECK(expr) cuda_check((expr), #expr)

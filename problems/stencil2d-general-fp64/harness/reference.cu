#include "reference.h"
#include "cuda_check.h"

namespace {
__global__ void step(const double* in, double* out, StencilSpec s) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= s.width || y >= s.height) return;
    const size_t p = size_t(y) * s.width + x;
    const int r = s.radius, side = 2 * r + 1;
    if (x < r || y < r || x >= s.width - r || y >= s.height - r) {
        out[p] = in[p];
        return;
    }
    double sum = 0;
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx)
            sum += s.weights[(dy + r) * side + dx + r] *
                   in[size_t(y + dy) * s.width + x + dx];
    out[p] = sum;
}
}

void reference_gpu(const double* in, double* out, const StencilSpec& s) {
    // Intentionally simple baseline: one global-memory stencil launch per step.
    static double* scratch = nullptr;
    static size_t capacity = 0;
    const size_t bytes = size_t(s.height) * s.width * sizeof(double);
    if (s.steps == 0) {
        CUDA_CHECK(cudaMemcpyAsync(out, in, bytes, cudaMemcpyDeviceToDevice, 0));
        return;
    }
    if (capacity < bytes) {
        if (scratch) CUDA_CHECK(cudaFree(scratch));
        scratch = nullptr;
        capacity = 0;
        CUDA_CHECK(cudaMalloc(&scratch, bytes));
        capacity = bytes;
    }
    const dim3 block(32, 8), grid((s.width + 31) / 32, (s.height + 7) / 8);
    const double* current = in;
    for (int t = 0; t < s.steps; ++t) {
        double* next = ((s.steps - t) % 2) ? out : scratch;
        step<<<grid, block>>>(current, next, s);
        CUDA_CHECK(cudaGetLastError());
        current = next;
    }
}

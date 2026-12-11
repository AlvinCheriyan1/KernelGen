#pragma once

// Row-major, contiguous H*W double arrays. See PROMPT.md for the contract.
struct StencilSpec {
    int height;
    int width;
    int steps;
    int radius;
    // Active prefix has (2*radius+1)^2 entries, dy-major then dx-major.
    // Host memory. Coefficients remain constant during this call only.
    double weights[81];
};

// Candidate entry point. Distinct device pointers; input/spec are immutable.
// Enqueue all work on the default stream before returning; no background work.
void sweep(const double* d_in, double* d_out, const StencilSpec& spec);

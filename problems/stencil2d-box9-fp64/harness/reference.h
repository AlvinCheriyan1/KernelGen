#pragma once
// CPU reference: in/out are host arrays of N*N doubles.
void reference_cpu(const double* in, double* out, int N, int T);
// GPU reference: naive fp64 baseline, one launch per step on stream 0.
// Retains scratch for warm timing; caller must synchronize before reading output.
void reference_gpu(const double* d_in, double* d_out, int N, int T);
// Optimized sweep from stencil.cu.
void sweep(const double* d_in, double* d_out, int N, int T);

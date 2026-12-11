#pragma once
#include "stencil.h"

// Evaluator-only entry points. Candidates must not call these.
void reference_cpu(const double* in, double* out, const StencilSpec& spec);
void reference_gpu(const double* in, double* out, const StencilSpec& spec);
// Magnitude recursion: start at abs(input), apply abs(weights) for all T steps.
// Host arrays; used for independent small-case verification of the GPU scale.
void reference_scale_cpu(const double* in, double* out, const StencilSpec& spec);

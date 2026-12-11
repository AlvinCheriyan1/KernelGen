#pragma once
#include "stencil.h"

// HpcKernelBench _build_weights for 2D star/box support (CORRECTNESS.md).
// Half the mass is on the center; forward neighbors have 3x backward mass.
inline StencilSpec hpc_spec(int height, int width, int steps, int radius, bool star) {
    StencilSpec s{};
    s.height=height; s.width=width; s.steps=steps; s.radius=radius;
    const int side=2*radius+1;
    double total=0;
    for (int dy=-radius; dy<=radius; ++dy) for (int dx=-radius; dx<=radius; ++dx) {
        if ((dy==0 && dx==0) || (star && dy!=0 && dx!=0)) continue;
        const double raw=(dy!=0 ? dy : dx)>0 ? 1.5 : 0.5;
        s.weights[(dy+radius)*side+dx+radius]=raw;
        total+=raw;
    }
    for (double& w : s.weights) w=0.5*w/total;
    s.weights[radius*side+radius]=0.5;
    return s;
}

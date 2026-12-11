#include "reference.h"
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <vector>

void reference_cpu(const double* in, double* out, const StencilSpec& s) {
    const size_t count = size_t(s.height) * s.width;
    std::vector<double> a(in, in + count), b(a);
    const int r = s.radius, side = 2 * r + 1;
    for (int t = 0; t < s.steps; ++t) {
        for (int y = r; y < s.height - r; ++y) {
            for (int x = r; x < s.width - r; ++x) {
                double sum = 0;
                for (int dy = -r; dy <= r; ++dy)
                    for (int dx = -r; dx <= r; ++dx)
                        sum += s.weights[(dy + r) * side + dx + r] *
                               a[size_t(y + dy) * s.width + x + dx];
                b[size_t(y) * s.width + x] = sum;
            }
        }
        a.swap(b);
    }
    std::copy(a.begin(), a.end(), out);
}

void reference_scale_cpu(const double* in, double* out, const StencilSpec& s) {
    const size_t count = size_t(s.height)*s.width;
    std::vector<double> magnitude(count);
    for (size_t k=0; k<count; ++k) magnitude[k] = std::abs(in[k]);
    StencilSpec absolute = s;
    const int side = 2*s.radius+1;
    for (int k=0; k<side*side; ++k) absolute.weights[k] = std::abs(s.weights[k]);
    reference_cpu(magnitude.data(), out, absolute);
}

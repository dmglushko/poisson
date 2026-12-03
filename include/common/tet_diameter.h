#pragma once

#include "mesh_properties.h"

#include <algorithm>
#include <cmath>

namespace poisson {

inline double tet_diameter(const MeshProperties& mesh, uint32_t element) noexcept {
    const auto& n = mesh.elements[element].node;
    double max_d2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            const auto& a = mesh.nodes[n[i]];
            const auto& b = mesh.nodes[n[j]];
            const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
            max_d2 = std::max(max_d2, dx * dx + dy * dy + dz * dz);
        }
    }
    return std::sqrt(max_d2);
}

} // namespace poisson

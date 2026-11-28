#pragma once

#include "mesh_properties.h"

#include <cstdint>
#include <string>
#include <vector>

// Shape and size statistics of a tetrahedral mesh (src/common/architecture.md).
//
// Shape measure: the normalized **mean ratio** of each tet K (not the radius ratio),
//     eta_K = 12 (3 V_K)^(2/3) / sum_{e in K} l_e^2,   in (0, 1],
// with V_K the volume and l_e the six edge lengths. It is 1 for a regular tet and tends to 0
// for any degenerate tet (needle, wedge, sliver, cap). It is invariant under translation,
// rotation, reflection and uniform scaling.
//
// Sizes: the diameter of a tet is its longest edge, h_K = max_{e in K} l_e. `h_min` and
// `h_max` are the smallest and largest h_K over the mesh.
//
// Each tet is scaled by 1 / h_K before its mean ratio is computed, so a mesh of any scale
// whose volumes are representable (e.g. lengths of 1e53 or 1e-60 nm) gives the same ratios
// without overflow or underflow in V_K^2. The outputs are the per-tet mean ratio, volume and
// diameter; every number in Info except time and the counts is a summary of them.
struct MeshQualityResult {
    struct Info {
        double                   time = 0;              // total, in seconds
        std::vector<std::string> warnings;
        uint64_t                 n_nodes = 0;
        uint64_t                 n_elements = 0;
        // Summary of the per-tet mean ratio (the output). Percentiles interpolate linearly
        // between order statistics (numpy's default): p = q (n - 1) on the sorted values.
        double mean_ratio_min = 0;
        double mean_ratio_p05 = 0;
        double mean_ratio_median = 0;
        double mean_ratio_mean = 0;
        double volume_min = 0;     // nm^3
        double volume_max = 0;     // nm^3
        double volume_total = 0;   // nm^3
        double h_min = 0;          // nm, smallest tet diameter (longest edge)
        double h_max = 0;          // nm, largest tet diameter (longest edge)
    };

    // Per tet, same index as MeshProperties::elements.
    std::vector<double> mean_ratio;   // in (0, 1]
    std::vector<double> volume;       // nm^3, positive
    std::vector<double> diameter;     // nm, h_K, positive
    Info                info;
};

// Throws std::invalid_argument for a mesh without tets, a non-finite node coordinate, a tet
// node index out of range, or a tet whose volume is not positive (inverted or flat) or not
// representable, and std::overflow_error if the total volume overflows.
MeshQualityResult mesh_quality(const MeshProperties& mesh);

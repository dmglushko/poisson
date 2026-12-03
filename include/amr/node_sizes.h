#pragma once

#include "mesh_properties.h"

#include <span>
#include <vector>

namespace poisson::amr {

// Projects one target size per tet onto the nodes: each node takes the smallest size of the
// tets that reference it. An empty `element_sizes` uses the current tet diameters. An
// unreferenced node gets the largest element size, or zero on a mesh without tets. The
// result follows input node order. Throws std::invalid_argument when a nonempty
// `element_sizes` has the wrong length.
std::vector<double> project_sizes_to_nodes(const MeshProperties& mesh, std::span<const double> element_sizes);

} // namespace poisson::amr

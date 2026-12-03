#include "amr/node_sizes.h"

#include "common/tet_diameter.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace poisson::amr {

std::vector<double> project_sizes_to_nodes(const MeshProperties& mesh, std::span<const double> element_sizes) {
    if (!element_sizes.empty() && element_sizes.size() != mesh.elements.size())
        throw std::invalid_argument("project_sizes_to_nodes: " + std::to_string(element_sizes.size()) +
                                    " sizes for " + std::to_string(mesh.elements.size()) + " tets");
    constexpr double unset = std::numeric_limits<double>::infinity();
    std::vector<double> sizes(mesh.nodes.size(), unset);
    double max_size = 0.0;
    for (uint32_t k = 0; k < mesh.elements.size(); ++k) {
        const double h = element_sizes.empty() ? poisson::tet_diameter(mesh, k) : element_sizes[k];
        max_size = std::max(max_size, h);
        for (uint32_t node : mesh.elements[k].node) sizes[node] = std::min(sizes[node], h);
    }
    for (double& h : sizes)
        if (h == unset) h = max_size;
    return sizes;
}

} // namespace poisson::amr

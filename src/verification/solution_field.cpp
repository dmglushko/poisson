#include "verification/solution_field.h"

#include <cmath>
#include <stdexcept>
#include <string>

FieldValue SolutionField::evaluate(uint32_t element, const std::array<double, 4>& barycentric,
                                   const std::array<double, 3>& x) const {
    if (element >= mesh_->elements.size())
        throw std::invalid_argument("SolutionField: tet " + std::to_string(element) + " is out of range (the mesh has " +
                                    std::to_string(mesh_->elements.size()) + ")");
    return value_at(element, barycentric, x);
}

double SolutionField::vertex_value(uint32_t element, int vertex) const {
    if (element >= mesh_->elements.size())
        throw std::invalid_argument("SolutionField: tet " + std::to_string(element) + " is out of range (the mesh has " +
                                    std::to_string(mesh_->elements.size()) + ")");
    if (vertex < 0 || vertex > 3) throw std::invalid_argument("SolutionField: vertex must be 0..3");
    return vertex_value_at(element, vertex);
}

double SolutionField::vertex_value_at(uint32_t element, int vertex) const {
    std::array<double, 4> barycentric{0, 0, 0, 0};
    barycentric[static_cast<std::size_t>(vertex)] = 1;
    return value_at(element, barycentric, mesh_->nodes[mesh_->elements[element].node[static_cast<std::size_t>(vertex)]]).u;
}

P1NodalField::P1NodalField(const MeshProperties& mesh, const std::vector<double>& u) : SolutionField(mesh), u_(&u) {
    if (u.size() != mesh.nodes.size())
        throw std::invalid_argument("P1NodalField: the field has " + std::to_string(u.size()) + " values for " +
                                    std::to_string(mesh.nodes.size()) + " nodes");
    for (const double v : u)
        if (!std::isfinite(v)) throw std::invalid_argument("P1NodalField: the field has non-finite values");
    grad_.resize(mesh.elements.size());
    for (std::size_t k = 0; k < mesh.elements.size(); ++k) {
        const auto& node = mesh.elements[k].node;
        for (const uint32_t n : node)
            if (n >= mesh.nodes.size())
                throw std::invalid_argument("P1NodalField: tet " + std::to_string(k) + " names node " + std::to_string(n) +
                                            ", but the mesh has " + std::to_string(mesh.nodes.size()));
        const auto& p0 = mesh.nodes[node[0]];
        double e[3][3];
        for (int i = 0; i < 3; ++i)
            for (int d = 0; d < 3; ++d) e[i][d] = mesh.nodes[node[i + 1]][d] - p0[d];
        // With the edges e_i = p_{i+1} - p_0 as rows of E, grad u_h solves E g = (u_{i+1} - u_0):
        // g = E^-1 du, with E^-1 = adj(E) / det(E).
        const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                           e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
        if (!std::isfinite(det)) throw std::invalid_argument("P1NodalField: tet " + std::to_string(k) + " has a non-finite coordinate");
        if (det == 0) throw std::invalid_argument("P1NodalField: tet " + std::to_string(k) + " has zero volume");
        const double du[3] = {u[node[1]] - u[node[0]], u[node[2]] - u[node[0]], u[node[3]] - u[node[0]]};
        // Columns of adj(E): the cross products of pairs of rows.
        const double c12[3] = {e[1][1] * e[2][2] - e[1][2] * e[2][1], e[1][2] * e[2][0] - e[1][0] * e[2][2],
                               e[1][0] * e[2][1] - e[1][1] * e[2][0]};
        const double c20[3] = {e[2][1] * e[0][2] - e[2][2] * e[0][1], e[2][2] * e[0][0] - e[2][0] * e[0][2],
                               e[2][0] * e[0][1] - e[2][1] * e[0][0]};
        const double c01[3] = {e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2],
                               e[0][0] * e[1][1] - e[0][1] * e[1][0]};
        for (int d = 0; d < 3; ++d) grad_[k][d] = (c12[d] * du[0] + c20[d] * du[1] + c01[d] * du[2]) / det;
    }
}

FieldValue P1NodalField::value_at(uint32_t element, const std::array<double, 4>& barycentric,
                                  const std::array<double, 3>& /*x*/) const {
    const auto& node = mesh().elements[element].node;
    FieldValue v;
    for (int i = 0; i < 4; ++i) v.u += barycentric[i] * (*u_)[node[i]];
    v.grad_u = grad_[element];
    return v;
}

double P1NodalField::vertex_value_at(uint32_t element, int vertex) const {
    return (*u_)[mesh().elements[element].node[static_cast<std::size_t>(vertex)]];
}

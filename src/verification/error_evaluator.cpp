#include "verification/error_evaluator.h"

#include "common/mesh_locator.h"
#include "common/quadrature.h"

#include "case_support.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

constexpr uint32_t none = std::numeric_limits<uint32_t>::max();

// For every mesh material, the index of the case material with the same name.
std::vector<std::size_t> case_materials(const MeshProperties& mesh, const VerificationCase& c) {
    std::vector<std::size_t> out;
    out.reserve(mesh.materials.size());
    for (const auto& m : mesh.materials) {
        try {
            out.push_back(c.material_index(m.name));
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("ErrorEvaluator: the mesh has material '" + m.name + "', which case '" +
                                        std::string(c.name()) + "' does not have");
        }
    }
    return out;
}

bool finite(const std::array<double, 3>& v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }

// A number for a warning, without std::to_string's fixed six decimals.
std::string number(double v) {
    std::ostringstream oss;
    oss << v;
    return oss.str();
}

}   // namespace

ErrorEvaluator::ErrorEvaluator(Settings settings) : settings_(settings) {
    if (settings_.quadrature_degree < 0 || settings_.quadrature_degree > max_quadrature_degree)
        throw std::invalid_argument("ErrorEvaluator: quadrature_degree must be in [0, " +
                                    std::to_string(max_quadrature_degree) + "]");
    if (!std::isfinite(settings_.exclusion_radius))
        throw std::invalid_argument("ErrorEvaluator: exclusion_radius must be finite");
    if (!std::isfinite(settings_.exclusion_radius * settings_.exclusion_radius))
        throw std::invalid_argument("ErrorEvaluator: exclusion_radius is too large (its square overflows)");
}

ErrorEvaluationResult ErrorEvaluator::evaluate(const SolutionField& field, const VerificationCase& c) const {
    const auto start = std::chrono::steady_clock::now();
    const MeshProperties& mesh = field.mesh();
    const VerificationProblem& problem = c.problem();

    // The mesh, the material weights and the radius are checked before anything else reads
    // them (mesh_mismatches included).
    verification_detail::require_valid_indices("ErrorEvaluator", mesh);
    for (std::size_t n = 0; n < mesh.nodes.size(); ++n)
        if (!finite(mesh.nodes[n]))
            throw std::invalid_argument("ErrorEvaluator: node " + std::to_string(n) + " has a non-finite coordinate");
    std::vector<double> volume(mesh.elements.size());
    for (std::size_t k = 0; k < mesh.elements.size(); ++k) {
        const auto& p = mesh.nodes;
        const auto& n = mesh.elements[k].node;
        double a[3], b[3], d[3];
        for (int i = 0; i < 3; ++i) {
            a[i] = p[n[1]][i] - p[n[0]][i];
            b[i] = p[n[2]][i] - p[n[0]][i];
            d[i] = p[n[3]][i] - p[n[0]][i];
        }
        volume[k] = (a[0] * (b[1] * d[2] - b[2] * d[1]) - a[1] * (b[0] * d[2] - b[2] * d[0]) + a[2] * (b[0] * d[1] - b[1] * d[0])) / 6;
        if (!(volume[k] > 0) || !std::isfinite(volume[k]))
            throw std::invalid_argument("ErrorEvaluator: tet " + std::to_string(k) + " does not have a positive volume");
    }
    for (const auto& m : mesh.materials) {
        if (m.is_metal) continue;
        if (!(m.eps_r > 0) || !std::isfinite(m.eps_r))
            throw std::invalid_argument("ErrorEvaluator: material '" + m.name + "' must have a finite eps_r > 0");
        if (!(m.screening_length >= 0) || !std::isfinite(m.screening_length))
            throw std::invalid_argument("ErrorEvaluator: material '" + m.name + "' must have a finite screening_length >= 0");
    }
    const double r0 = settings_.exclusion_radius < 0 ? problem.default_exclusion_radius : settings_.exclusion_radius;
    if (!(r0 >= 0) || !std::isfinite(r0) || !std::isfinite(r0 * r0))
        throw std::invalid_argument("ErrorEvaluator: the exclusion radius " + number(r0) +
                                    " must be finite and >= 0, with a finite square");

    if (settings_.check_mesh) {
        const auto mismatches = mesh_mismatches(mesh, c);
        if (!mismatches.empty()) {
            std::string message = "ErrorEvaluator: the mesh does not match case '" + std::string(c.name()) + "':";
            for (const auto& m : mismatches) message += "\n  " + m;
            throw std::invalid_argument(message);
        }
    }
    const std::vector<std::size_t> material = case_materials(mesh, c);

    ErrorEvaluationResult result;
    auto& info = result.info;
    result.exclusion_radius = r0;

    // Whole tets intersecting an exclusion ball, as PointSourceRule::exclude_radius does.
    std::vector<uint8_t> excluded(mesh.elements.size(), 0);
    if (r0 > 0) {
        std::optional<MeshLocator> locator;
        std::vector<uint32_t> hits;
        uint32_t outside = 0;
        for (const auto& charge : problem.charges) {
            if (charge.value == 0) continue;
            if (!locator) locator.emplace(mesh);
            locator->query_sphere(charge.position, r0, hits);
            if (hits.empty()) ++outside;
            for (const uint32_t k : hits) excluded[k] = 1;
        }
        if (outside > 0)
            info.warnings.push_back(std::to_string(outside) + " charge exclusion balls intersect no tets");
    }

    const auto rule = tet_rule(settings_.quadrature_degree);
    const std::size_t n_elements = mesh.elements.size();
    result.element_l2_squared.assign(n_elements, 0);
    result.element_h1_squared.assign(n_elements, 0);
    result.element_energy_squared.assign(n_elements, 0);
    result.element_l2_exact_squared.assign(n_elements, 0);
    result.element_h1_exact_squared.assign(n_elements, 0);
    result.element_energy_exact_squared.assign(n_elements, 0);
    result.element_measured_volume.assign(n_elements, 0);
    result.element_kind.assign(n_elements, ErrorEvaluationResult::Measured);
    std::vector<uint32_t> metal_owner(mesh.nodes.size(), none), measured_owner(mesh.nodes.size(), none);
    double l2 = 0, h1 = 0, energy = 0, l2_exact = 0, h1_exact = 0, energy_exact = 0;

    for (uint32_t k = 0; k < n_elements; ++k) {
        const auto& element = mesh.elements[k];
        const MeshProperties::Material& mat = mesh.materials[element.material];
        if (mat.is_metal) {
            result.element_kind[k] = ErrorEvaluationResult::Metal;
            ++info.metal_elements;
            for (const uint32_t n : element.node)
                if (metal_owner[n] == none) metal_owner[n] = k;
            continue;
        }
        if (excluded[k]) {
            result.element_kind[k] = ErrorEvaluationResult::Excluded;
            ++info.excluded_elements;
            continue;
        }
        for (const uint32_t n : element.node)
            if (measured_owner[n] == none) measured_owner[n] = k;

        const std::size_t m = material[element.material];
        const double eps = mat.eps_r;
        const double reaction =
            mesh.screened && mat.screening_length > 0 ? mat.eps_r / (mat.screening_length * mat.screening_length) : 0;
        double el_l2 = 0, el_h1 = 0, el_energy = 0, el_l2_exact = 0, el_h1_exact = 0, el_energy_exact = 0, el_volume = 0;
        for (const auto& q : rule) {
            std::array<double, 3> x{0, 0, 0};
            for (int i = 0; i < 4; ++i) {
                const auto& p = mesh.nodes[element.node[i]];
                for (int d = 0; d < 3; ++d) x[d] += q.barycentric[i] * p[d];
            }
            const FieldValue fh = field.evaluate(k, q.barycentric, x);
            if (!std::isfinite(fh.u) || !finite(fh.grad_u))
                throw std::invalid_argument("ErrorEvaluator: the computed field is not finite at a quadrature point of tet " +
                                            std::to_string(k));
            const double ue = c.u(x, m);
            const auto ge = c.grad_u(x, m);
            if (!std::isfinite(ue) || !finite(ge)) {
                if (r0 > 0)
                    throw std::runtime_error("ErrorEvaluator: the exact solution is not finite at a quadrature point of tet " +
                                             std::to_string(k) + ", outside every exclusion ball");
                ++info.skipped_points;   // exactly on a charge
                continue;
            }
            const double w = q.weight * volume[k];
            const double e = fh.u - ue;
            double dg2 = 0, ge2 = 0;
            for (int d = 0; d < 3; ++d) {
                dg2 += (fh.grad_u[d] - ge[d]) * (fh.grad_u[d] - ge[d]);
                ge2 += ge[d] * ge[d];
            }
            el_l2 += w * e * e;
            el_h1 += w * dg2;
            el_energy += w * (eps * dg2 + reaction * e * e);
            el_l2_exact += w * ue * ue;
            el_h1_exact += w * ge2;
            el_energy_exact += w * (eps * ge2 + reaction * ue * ue);
            el_volume += w;
        }
        result.element_l2_squared[k] = el_l2;
        result.element_h1_squared[k] = el_h1;
        result.element_energy_squared[k] = el_energy;
        result.element_l2_exact_squared[k] = el_l2_exact;
        result.element_h1_exact_squared[k] = el_h1_exact;
        result.element_energy_exact_squared[k] = el_energy_exact;
        result.element_measured_volume[k] = el_volume;
        for (const double v : {el_l2, el_h1, el_energy, el_l2_exact, el_h1_exact, el_energy_exact})
            if (!std::isfinite(v))
                throw std::overflow_error("ErrorEvaluator: a squared norm overflows on tet " + std::to_string(k));
        l2 += el_l2;
        h1 += el_h1;
        energy += el_energy;
        l2_exact += el_l2_exact;
        h1_exact += el_h1_exact;
        energy_exact += el_energy_exact;
        info.measured_volume += el_volume;
    }

    result.node_error.assign(mesh.nodes.size(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t n = 0; n < mesh.nodes.size(); ++n) {
        const bool metal = metal_owner[n] != none;
        const uint32_t k = metal ? metal_owner[n] : measured_owner[n];
        if (k == none) continue;
        const auto& element = mesh.elements[k];
        int vertex = 0;
        while (element.node[static_cast<std::size_t>(vertex)] != n) ++vertex;
        const double uh = field.vertex_value(k, vertex);
        if (!std::isfinite(uh))
            throw std::invalid_argument("ErrorEvaluator: the computed field is not finite at node " + std::to_string(n));
        const double ue = c.u(mesh.nodes[n], material[element.material]);
        if (!std::isfinite(ue)) {
            if (r0 > 0)
                throw std::runtime_error("ErrorEvaluator: the exact solution is not finite at node " + std::to_string(n) +
                                         ", outside every exclusion ball");
            continue;   // exactly on a charge
        }
        const double err = uh - ue;
        if (!std::isfinite(err))
            throw std::overflow_error("ErrorEvaluator: the error at node " + std::to_string(n) + " overflows");
        result.node_error[n] = err;
        if (metal) info.metal_potential_error = std::max(info.metal_potential_error, std::abs(err));
        else info.max_error = std::max(info.max_error, std::abs(err));
    }

    info.l2_error = std::sqrt(l2);
    info.h1_error = std::sqrt(h1);
    info.energy_error = std::sqrt(energy);
    info.l2_exact = std::sqrt(l2_exact);
    info.h1_exact = std::sqrt(h1_exact);
    info.energy_exact = std::sqrt(energy_exact);
    for (const auto& [name, value] : {std::pair<const char*, double>{"l2_error", info.l2_error},
                                      {"h1_error", info.h1_error},
                                      {"energy_error", info.energy_error},
                                      {"l2_exact", info.l2_exact},
                                      {"h1_exact", info.h1_exact},
                                      {"energy_exact", info.energy_exact},
                                      {"max_error", info.max_error},
                                      {"metal_potential_error", info.metal_potential_error},
                                      {"measured_volume", info.measured_volume}})
        if (!std::isfinite(value)) throw std::overflow_error(std::string("ErrorEvaluator: ") + name + " overflows");

    bool charged = false;
    for (const auto& charge : problem.charges) charged = charged || charge.value != 0;
    if (charged && r0 == 0)
        info.warnings.push_back("no exclusion radius around the charges: the H1 seminorm and energy norm of the exact "
                                "solution diverge at a point charge, so h1_error, energy_error, their exact norms and "
                                "max_error depend on where the quadrature points and nodes fall");
    if (info.skipped_points > 0)
        info.warnings.push_back(std::to_string(info.skipped_points) +
                                " quadrature points were skipped because the exact solution is not finite there (on a charge)");
    if (info.measured_volume == 0)
        info.warnings.push_back("nothing was measured: every tet is a metal or inside an exclusion ball");
    if (problem.boundary_error_bound > 0)
        info.warnings.push_back("the boundary conditions only approximate the exact solution (boundary_error_bound = " +
                                number(problem.boundary_error_bound) + " V); errors below that are not meaningful");
    info.time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

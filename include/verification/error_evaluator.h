#pragma once

#include "verification/solution_field.h"
#include "verification/verification_case.h"

#include <cstdint>
#include <string>
#include <vector>

// The error of a computed field against the exact solution of a case, on the field's own mesh
// (src/verification/architecture.md). The field is any SolutionField (P1NodalField today),
// so the norms do not depend on how a solution is stored.
//
// Norms, over the measured region Omega_m (non-metal tets that are not excluded), with
// e = u_h - u, and per tet eps = eps_r and c = eps_r / lambda^2 when mesh.screened and
// screening_length > 0 (else 0), as in -div(eps_r grad u) + c u = f:
//     L2:     ||e||^2   = int e^2
//     H1:     |e|_1^2   = int |grad e|^2                      (seminorm)
//     energy: ||e||_E^2 = int (eps |grad e|^2 + c e^2)
// and the same norms of the exact solution u over Omega_m, for relative errors.
//
// Exclusion around charges (radius r0, matching the AMR PointSourceRule::exclude_radius):
// with r0 > 0, every non-metal tet that intersects the closed ball |x - p| <= r0 around a
// charge with a non-zero value (MeshLocator::query_sphere) is left out as a whole. With
// r0 = 0 nothing is excluded, and quadrature points or nodes where the exact solution is not
// finite (exactly on a charge) are skipped. The H1 and energy norms of u diverge at a point
// charge, so they are only meaningful with r0 > 0. A computed field that is not finite
// somewhere is always an error, never skipped.
//
// Nodes: a node is measured when it belongs to a measured tet or a metal tet. It belongs to
// the first metal tet containing it if there is one (it is then checked against the metal's
// potential), else to the first measured tet containing it; its value is that tet's
// SolutionField::vertex_value and the exact solution uses that tet's material. Nodes that
// belong only to excluded tets (in particular every node inside an exclusion ball) are not
// measured.
//
// Outputs are everything needed to recompute the summaries in Info: per tet the squared
// error and exact norms, the measured volume and the kind (measured, excluded, metal), and
// per node the error. Every Info number except time and skipped_points is a sum or maximum
// over them (max_error and metal_potential_error split node_error by whether the node
// belongs to a metal tet).
struct ErrorEvaluationResult {
    enum ElementKind : uint8_t { Measured = 0, Excluded = 1, Metal = 2 };

    struct Info {
        double                   time = 0;
        std::vector<std::string> warnings;
        double   l2_error = 0;                // ||u_h - u||_L2 over the measured region [V nm^1.5]
        double   h1_error = 0;                // |u_h - u|_H1 seminorm [V nm^0.5]
        double   energy_error = 0;            // ||u_h - u||_E, eps_r-weighted energy norm [V nm^0.5]
        double   l2_exact = 0;                // ||u||_L2 over the same region, for relative errors
        double   h1_exact = 0;                // |u|_H1 over the same region
        double   energy_exact = 0;            // ||u||_E over the same region
        double   max_error = 0;               // max |u_h - u| over the measured non-metal nodes [V]
        double   metal_potential_error = 0;   // max |u_h - u| over nodes of metal tets [V]
        double   measured_volume = 0;         // nm^3, the quadrature weight of the measured points
        uint64_t excluded_elements = 0;       // non-metal tets inside an exclusion ball
        uint64_t metal_elements = 0;          // metal tets (not measured by the norms)
        uint64_t skipped_points = 0;          // quadrature points where the exact solution is not finite (on a charge)
    };

    double exclusion_radius = 0;   // nm, as used (the setting, or the case's default)
    // Per tet (same index as MeshProperties::elements); 0 for metal and excluded tets.
    std::vector<double>  element_l2_squared;           // int_K (u_h - u)^2
    std::vector<double>  element_h1_squared;           // int_K |grad(u_h - u)|^2
    std::vector<double>  element_energy_squared;       // int_K (eps |grad(u_h - u)|^2 + c (u_h - u)^2)
    std::vector<double>  element_l2_exact_squared;     // int_K u^2
    std::vector<double>  element_h1_exact_squared;     // int_K |grad u|^2
    std::vector<double>  element_energy_exact_squared; // int_K (eps |grad u|^2 + c u^2)
    std::vector<double>  element_measured_volume;      // sum of the weights of the measured points [nm^3]
    std::vector<uint8_t> element_kind;                 // ElementKind
    std::vector<double>  node_error;                   // per node: u_h - u; NaN where not measured
    Info                 info;
};

class ErrorEvaluator {
public:
    struct Settings {
        double exclusion_radius = -1;   // nm; negative = the case's default_exclusion_radius
        int    quadrature_degree = 4;   // exactness degree of the tet rule, 0..max_quadrature_degree
        bool   check_mesh = true;       // reject a mesh that does not match the case (mesh_mismatches)
    };

    ErrorEvaluator() = default;
    // Throws std::invalid_argument for a degree out of range or a non-finite radius (or one
    // whose square overflows).
    explicit ErrorEvaluator(Settings settings);

    const Settings& settings() const { return settings_; }

    // Every mesh material must be a material of the case (by name). Throws
    // std::invalid_argument, before anything is measured, if a tet or boundary triangle names
    // a node, material or boundary condition out of range, a node is not finite, a tet does
    // not have a positive volume, a dielectric has eps_r <= 0 or a negative or non-finite
    // screening length, the exclusion radius (also the case's default) is negative or its
    // square is not finite, a material is missing, or (with check_mesh) the mesh does not
    // match the case, listing the mismatches. Throws std::invalid_argument if the field is not
    // finite at a quadrature point or measured node, std::runtime_error if the exact solution
    // is not finite outside every exclusion ball (r0 > 0), and std::overflow_error if a norm
    // or maximum overflows.
    ErrorEvaluationResult evaluate(const SolutionField& field, const VerificationCase& c) const;

private:
    Settings settings_{};
};

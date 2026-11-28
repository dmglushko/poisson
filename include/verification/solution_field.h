#pragma once

#include "mesh_properties.h"

#include <array>
#include <cstdint>
#include <vector>

// A computed potential on a mesh, as the ErrorEvaluator sees it: something that gives u_h
// and grad u_h at a point inside a tet. It hides how the solution is stored, so a P1 nodal
// array (P1NodalField) and the future P3M `Solution` (FEM field plus an analytical correction
// near each charge, issue #6) are measured by the same code.
//
// Units as everywhere: u in V, grad u in V/nm, positions in nm.

struct FieldValue {
    double                u = 0;
    std::array<double, 3> grad_u{};
};

class SolutionField {
public:
    virtual ~SolutionField() = default;

    // The mesh the field is defined on. Non-owning: the mesh must outlive the field.
    const MeshProperties& mesh() const { return *mesh_; }

    // u_h and grad u_h at the point x inside tet `element`, whose barycentric coordinates in
    // that tet are `barycentric` (callers pass both, so implementations need not recompute
    // either). The value is the limit from inside `element`, which matters on faces where the
    // gradient jumps. Throws std::invalid_argument for an element out of range.
    FieldValue evaluate(uint32_t element, const std::array<double, 4>& barycentric, const std::array<double, 3>& x) const;

    // u_h at local vertex `vertex` (0..3) of tet `element`, as the limit from inside that tet.
    // Throws std::invalid_argument for an element or vertex out of range.
    double vertex_value(uint32_t element, int vertex) const;

protected:
    explicit SolutionField(const MeshProperties& mesh) : mesh_(&mesh) {}

private:
    virtual FieldValue value_at(uint32_t element, const std::array<double, 4>& barycentric,
                                const std::array<double, 3>& x) const = 0;
    // Default: value_at() at the vertex's unit barycentric coordinates and its node position.
    virtual double vertex_value_at(uint32_t element, int vertex) const;

    const MeshProperties* mesh_;
};

// A continuous piecewise-linear field given by one value per node (a NodalField's `u`):
// u_h = sum_i lambda_i u_i in each tet, with a constant gradient per tet (computed once in the
// constructor). Non-owning: `mesh` and `u` must outlive the field and stay unchanged.
class P1NodalField final : public SolutionField {
public:
    // Throws std::invalid_argument if u does not have one finite value per node, a tet names a
    // node out of range or has a non-finite coordinate, or a tet has zero volume.
    P1NodalField(const MeshProperties& mesh, const std::vector<double>& u);
    // The field keeps references: temporaries would dangle.
    P1NodalField(const MeshProperties&&, const std::vector<double>&) = delete;
    P1NodalField(const MeshProperties&, const std::vector<double>&&) = delete;

    const std::vector<double>& values() const { return *u_; }

private:
    FieldValue value_at(uint32_t element, const std::array<double, 4>& barycentric,
                        const std::array<double, 3>& x) const override;
    double vertex_value_at(uint32_t element, int vertex) const override;

    const std::vector<double>*         u_;
    std::vector<std::array<double, 3>> grad_;   // grad u_h per tet
};
